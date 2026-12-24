"""A minimal MCP server over stateless Streamable HTTP.

It speaks the subset of the Model Context Protocol that a tool server needs:
``initialize``, ``ping``, ``tools/list`` and ``tools/call``. Each POST holds one
JSON-RPC message and gets one JSON reply. There is no session and no event
stream. The read and report tools are the assistant's, built from the same
contracts, so an MCP client and the Telegram assistant see the same data. The
write tools call the same services as the web page and the JSON API.
"""

import datetime
import html
import json
import re
from decimal import Decimal
from typing import Annotated, Literal, Protocol, TypeAlias, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)
from pydantic.alias_generators import to_camel
from pydantic.types import StrictBool, StrictInt, StrictStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sqlalchemy.exc import IntegrityError

from financial_dashboard.db import Account, EmailSource, FetchRule, StatementUpload
from financial_dashboard.db.enums import EmailKind, ManualCategory, ManualKind

from financial_dashboard.schemas.receivables import ReceivableRead
from financial_dashboard.schemas.sources import RuleRead
from financial_dashboard.services import fetch_config
from financial_dashboard.services import manual_items
from financial_dashboard.services.assistant.context import ToolResult
from financial_dashboard.services.assistant.contracts import (
    Answer,
    GetCardDues,
    GetCashflowSummary,
    GetHoldings,
    GetInvestmentFlows,
    GetNetworth,
    ListAccounts,
    ListReceivables,
    ListTransactions,
    ShowTransactions,
    StrictModel,
)
from financial_dashboard.services.assistant.mutations import MutationRejected
from financial_dashboard.services.assistant.packs import tool_name
from financial_dashboard.services.assistant.reads import (
    dispatch_read,
    read_transactions,
)
from financial_dashboard.services.assistant.reports import render_report
from financial_dashboard.services.categorization.normalize import (
    redact_names,
    redact_pii,
)
from financial_dashboard.services.categorization.vocabulary import get_active_slugs
from financial_dashboard.services.settings import get_redact_name_tokens
from financial_dashboard.services.account_reads import get_account_detail
from financial_dashboard.services.account_writes import (
    AccountChanges,
    CardChanges,
    add_card,
    create_account,
    delete_account,
    delete_card,
    update_account,
    update_card,
)
from financial_dashboard.services.statements.reprocess_failed import (
    reprocess_failed_statement_emails,
)
from financial_dashboard.services.statements.delete import delete_statement
from financial_dashboard.services.statement_payments import (
    set_statement_payment_status,
    settle_provisional_payment,
    statement_payments,
)
from financial_dashboard.schemas.transactions import TransactionRead
from financial_dashboard.services.transfer_pairs import (
    confirm_transfer_pair,
    suggest_transfer_pairs,
)

# The newest version first. A client that asks for another gets the newest.
# 2025-03-26 is left out: it allows batches, which this server does not take.
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18")
SERVER_NAME = "financial-dashboard"
SERVER_VERSION = "0.1.0"
INSTRUCTIONS = """\
Access to one person's bank, card, investment and cashflow records. Most tools
only read. set_card_bill_status and settle_card_payment change a card bill.
pair_self_transfer makes a row from list_self_transfer_pairs a self-transfer.
create_account, update_account, add_card and update_card change accounts and
cards. delete_account and delete_card are dry runs unless dry_run is false.
create_fetch_rule, update_fetch_rule and delete_fetch_rule change the email
fetch rules. delete_fetch_rule is a dry run unless dry_run is false.
start_email_poll fetches new mail now, and reparse_failed reads the failed
emails, SMS or statement emails again.
The manual item tools change the manual assets and liabilities of the net
worth. delete_manual_value is a dry run unless dry_run is false.
delete_statement deletes a stored statement; it is a dry run unless dry_run
is false.
Amounts are in INR unless a row names another currency. Dates are YYYY-MM-DD.
A financial year (FY) runs from 1 April to 31 March.
For totals, use a report tool: get_cashflow_summary, get_investment_flows or
show_transactions. Their totals follow the dashboard's rules for excluded rows
and account scope, so never add up rows from list_transactions yourself.
list_transactions returns at most 20 rows. Narrow it with filters, such as
search for a merchant, a category slug, an account_id from list_accounts, or a
date range. Names that the owner hides read as [redacted-name].
For a card bill, list_card_payments gives the statement_id, the payments that
pay it and the provisional payment SMS that settle_card_payment can record."""
EMPTY_LIST_HINT = (
    "No row matched every filter. list_accounts gives the account and card ids "
    "for account_id and card_id, and the server instructions list the category "
    "slugs."
)
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
# An Indian PAN, which a CAS snapshot label can hold.
PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]+>")
AccountBank = Annotated[
    StrictStr, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
]
AccountLabel = Annotated[
    StrictStr, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
CardMask = Annotated[
    StrictStr, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)
]
RuleBank = Annotated[
    StrictStr, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
ItemName = Annotated[
    StrictStr, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
# A JSON number loses cents, so a value is a decimal string such as "1500.50".
MoneyText = Annotated[StrictStr, StringConstraints(pattern=r"^-?\d{1,14}(\.\d{1,2})?$")]


class ListCardPayments(StrictModel):
    """Read the payment state of the current bill of one credit card account."""

    name: Literal["list_card_payments"]
    account_id: StrictInt = Field(gt=0)


class SetCardBillStatus(StrictModel):
    """Mark a card bill paid or unpaid by hand."""

    name: Literal["set_card_bill_status"]
    statement_id: StrictInt = Field(gt=0)
    status: Literal["paid", "unpaid"]


class SettleCardPayment(StrictModel):
    """Record a provisional payment SMS as a credit of a card bill."""

    name: Literal["settle_card_payment"]
    statement_id: StrictInt = Field(gt=0)
    sms_id: StrictInt = Field(gt=0)


class ListSelfTransferPairs(StrictModel):
    """List unpaired self-transfer legs with the rows that can pair them."""

    name: Literal["list_self_transfer_pairs"]


class PairSelfTransfer(StrictModel):
    """Make one candidate the other leg of an unpaired self-transfer."""

    name: Literal["pair_self_transfer"]
    leg_id: StrictInt = Field(gt=0)
    candidate_id: StrictInt = Field(gt=0)


class PairRow(BaseModel):
    """One leg or candidate of a self-transfer pair, with names hidden."""

    id: int
    transaction_date: datetime.date | None
    account_id: int | None
    direction: str
    amount: Decimal
    currency: str | None
    category: str | None
    counterparty: str | None


class PairSuggestion(BaseModel):
    """An unpaired self-transfer leg and its candidates, nearest first."""

    leg: PairRow
    candidates: list[PairRow]


class CreateAccount(StrictModel):
    """Create an account, as the accounts page does."""

    name: Literal["create_account"]
    bank: AccountBank
    label: AccountLabel
    type: Literal["bank_account", "credit_card", "debit_card"]
    account_number: StrictStr | None = Field(default=None, max_length=64)


class UpdateAccount(StrictModel):
    """Change the bank, label, type or number of an account."""

    name: Literal["update_account"]
    account_id: StrictInt = Field(gt=0)
    bank: AccountBank | None = None
    label: AccountLabel | None = None
    type: Literal["bank_account", "credit_card", "debit_card"] | None = None
    account_number: StrictStr | None = Field(default=None, max_length=64)


class DeleteAccount(StrictModel):
    """Delete an account. Its transactions stay."""

    name: Literal["delete_account"]
    account_id: StrictInt = Field(gt=0)
    dry_run: StrictBool = True


class AddCard(StrictModel):
    """Add a card to an account."""

    name: Literal["add_card"]
    account_id: StrictInt = Field(gt=0)
    card_mask: CardMask
    label: StrictStr = Field(default="", max_length=64)
    is_primary: StrictBool = False
    is_family: StrictBool = False


class UpdateCard(StrictModel):
    """Change the label or the flags of a card."""

    name: Literal["update_card"]
    account_id: StrictInt = Field(gt=0)
    card_id: StrictInt = Field(gt=0)
    label: StrictStr | None = Field(default=None, max_length=64)
    is_primary: StrictBool | None = None
    is_family: StrictBool | None = None


class DeleteCard(StrictModel):
    """Delete a card. Its transactions stay."""

    name: Literal["delete_card"]
    account_id: StrictInt = Field(gt=0)
    card_id: StrictInt = Field(gt=0)
    dry_run: StrictBool = True


class ListFetchRules(StrictModel):
    """Read the email fetch rules."""

    name: Literal["list_fetch_rules"]


class CreateFetchRule(StrictModel):
    """Create an email fetch rule, as the rules page does."""

    name: Literal["create_fetch_rule"]
    bank: RuleBank
    sender: StrictStr | None = Field(default=None, max_length=256)
    subject: StrictStr | None = Field(default=None, max_length=256)
    folder: StrictStr | None = Field(default=None, max_length=256)
    source_id: StrictInt | None = Field(default=None, gt=0)
    email_kind: EmailKind | None = None


class UpdateFetchRule(StrictModel):
    """Change the fields of an email fetch rule."""

    name: Literal["update_fetch_rule"]
    rule_id: StrictInt = Field(gt=0)
    bank: RuleBank | None = None
    sender: StrictStr | None = Field(default=None, max_length=256)
    subject: StrictStr | None = Field(default=None, max_length=256)
    folder: StrictStr | None = Field(default=None, max_length=256)
    source_id: StrictInt | None = Field(default=None, gt=0)
    email_kind: EmailKind | None = None
    enabled: StrictBool | None = None


class DeleteFetchRule(StrictModel):
    """Delete an email fetch rule."""

    name: Literal["delete_fetch_rule"]
    rule_id: StrictInt = Field(gt=0)
    dry_run: StrictBool = True


class StartEmailPoll(StrictModel):
    """Start an email poll now, as the poll button on the dashboard does."""

    name: Literal["start_email_poll"]


class ReparseFailed(StrictModel):
    """Read every failed email, SMS or statement email again."""

    name: Literal["reparse_failed"]
    source: Literal["emails", "sms", "statements"]


class PollTrigger(Protocol):
    """The part of the fetch service that starts a poll."""

    async def trigger_poll(self) -> bool:
        """Start a poll in the background.

        Returns:
            True when this call started a poll.
        """
        ...


class ListManualItems(StrictModel):
    """Read the manual assets and liabilities with their values."""

    name: Literal["list_manual_items"]


class CreateManualItem(StrictModel):
    """Create a manual asset or liability with its first value."""

    name: Literal["create_manual_item"]
    item_name: ItemName
    kind: ManualKind
    category: ManualCategory = ManualCategory.other
    value: MoneyText
    as_of_date: datetime.date = Field(strict=False)
    notes: StrictStr | None = Field(default=None, max_length=2000)


class RecordManualValue(StrictModel):
    """Record the value of a manual item on a date."""

    name: Literal["record_manual_value"]
    item_id: StrictInt = Field(gt=0)
    value: MoneyText
    as_of_date: datetime.date = Field(strict=False)


class DeactivateManualItem(StrictModel):
    """Hide a manual item from the net worth."""

    name: Literal["deactivate_manual_item"]
    item_id: StrictInt = Field(gt=0)


class EditManualValue(StrictModel):
    """Change the value and the date of one recorded value."""

    name: Literal["edit_manual_value"]
    snapshot_id: StrictInt = Field(gt=0)
    value: MoneyText
    as_of_date: datetime.date = Field(strict=False)


class DeleteManualValue(StrictModel):
    """Delete one recorded value of a manual item."""

    name: Literal["delete_manual_value"]
    snapshot_id: StrictInt = Field(gt=0)
    dry_run: StrictBool = True


class DeleteStatement(StrictModel):
    """Delete one stored statement and its PDF. Its transactions stay."""

    name: Literal["delete_statement"]
    kind: Literal["cc", "bank"]
    statement_id: StrictInt = Field(gt=0)
    dry_run: StrictBool = True


READ_TOOLS = (ListTransactions, ListAccounts, ListReceivables)
REPORT_TOOLS = (
    ShowTransactions,
    GetCashflowSummary,
    GetInvestmentFlows,
    GetHoldings,
    GetNetworth,
    GetCardDues,
)
CARD_TOOLS = (ListCardPayments, SetCardBillStatus, SettleCardPayment)
PAIR_TOOLS = (ListSelfTransferPairs, PairSelfTransfer)
ACCOUNT_TOOLS = (
    CreateAccount,
    UpdateAccount,
    DeleteAccount,
    AddCard,
    UpdateCard,
    DeleteCard,
)
RULE_TOOLS = (ListFetchRules, CreateFetchRule, UpdateFetchRule, DeleteFetchRule)
RuleCall: TypeAlias = (
    ListFetchRules | CreateFetchRule | UpdateFetchRule | DeleteFetchRule
)
OPS_TOOLS = (StartEmailPoll, ReparseFailed)
MANUAL_TOOLS = (
    ListManualItems,
    CreateManualItem,
    RecordManualValue,
    DeactivateManualItem,
    EditManualValue,
    DeleteManualValue,
)
ManualCall: TypeAlias = (
    ListManualItems
    | CreateManualItem
    | RecordManualValue
    | DeactivateManualItem
    | EditManualValue
    | DeleteManualValue
)
STATEMENT_TOOLS = (DeleteStatement,)
McpCall: TypeAlias = Annotated[
    ListTransactions
    | ListAccounts
    | ListReceivables
    | ShowTransactions
    | GetCashflowSummary
    | GetInvestmentFlows
    | GetHoldings
    | GetNetworth
    | GetCardDues
    | ListCardPayments
    | SetCardBillStatus
    | SettleCardPayment
    | ListSelfTransferPairs
    | PairSelfTransfer
    | CreateAccount
    | UpdateAccount
    | DeleteAccount
    | AddCard
    | UpdateCard
    | DeleteCard
    | ListFetchRules
    | CreateFetchRule
    | UpdateFetchRule
    | DeleteFetchRule
    | StartEmailPoll
    | ReparseFailed
    | ListManualItems
    | CreateManualItem
    | RecordManualValue
    | DeactivateManualItem
    | EditManualValue
    | DeleteManualValue
    | DeleteStatement,
    Field(discriminator="name"),
]
CALL_ADAPTER: TypeAdapter[McpCall] = TypeAdapter(McpCall)
TOOL_MODELS: dict[str, type[StrictModel]] = {
    tool_name(model): model
    for model in (
        *READ_TOOLS,
        *REPORT_TOOLS,
        *CARD_TOOLS,
        *PAIR_TOOLS,
        *ACCOUNT_TOOLS,
        *RULE_TOOLS,
        *OPS_TOOLS,
        *MANUAL_TOOLS,
        *STATEMENT_TOOLS,
    )
}
TOOL_DESCRIPTIONS = {
    "list_transactions": (
        "Read up to 20 transaction rows that match the filters, newest first, "
        "to find or explain them. Give transaction_ids to read rows by id."
    ),
    "list_accounts": "List the accounts and their cards, with ids and names.",
    "list_receivables": (
        "List money that a person owes the owner (receivable) or that the owner "
        "owes a person (payable), with links to transactions."
    ),
    "show_transactions": (
        "Report the rows that match one set of filters, with their count, "
        "debit and credit totals."
    ),
    "get_cashflow_summary": (
        "Report income, spending, investment and cashflow totals of the bank "
        "accounts over an inclusive date range."
    ),
    "get_investment_flows": (
        "Report money put into and taken out of investments over a date range, "
        "by counterparty."
    ),
    "get_holdings": "Report current funds and stocks with their value and units.",
    "get_networth": (
        "Report net worth, assets, liabilities and the latest balance of every account."
    ),
    "get_card_dues": (
        "Report the latest bill, due date and payment status of each credit card."
    ),
    "list_card_payments": (
        "Read the current bill of one credit card account: statement_id, amount "
        "due, payment status, the credits that pay it, and the provisional "
        "payment SMS (sms_id) that no credit pays yet."
    ),
    "set_card_bill_status": (
        "Mark a card bill paid or unpaid by hand. Paid sets the full amount due "
        "as paid. Use it when the bank sent no payment alert."
    ),
    "settle_card_payment": (
        "Record a provisional payment SMS from list_card_payments as a credit "
        "of the bill, when the bank never sends the settlement message."
    ),
    "list_self_transfer_pairs": (
        "List self-transfer legs with no other leg, each with the rows on "
        "another bank account that can be the other leg. Amount and date are "
        "weak evidence: ask the owner before a pair."
    ),
    "pair_self_transfer": (
        "Make one candidate from list_self_transfer_pairs a self-transfer, so it "
        "pairs with the leg. Adds no row. Refused when the rows changed."
    ),
    "create_account": (
        "Create a bank, credit card or debit card account. A credit card with "
        "an account_number gets a primary card. Orphan rows of the bank link "
        "to it. Returns the account."
    ),
    "update_account": (
        "Change the bank, label, type or account_number of an account. Fields "
        "that are left out stay. Returns the account."
    ),
    "delete_account": (
        "Delete an account. Its transactions stay but lose the link. An account "
        "with statements or balance snapshots stays. By default it is a dry run "
        "that only counts those rows; set dry_run false to delete."
    ),
    "add_card": "Add a card (masked number) to an account. Returns the account.",
    "update_card": (
        "Change the label, primary flag or family flag of a card. Fields that "
        "are left out stay. Returns the account."
    ),
    "delete_card": (
        "Delete a card. Its transactions stay but lose the link. By default it "
        "is a dry run that only counts them; set dry_run false to delete."
    ),
    "list_fetch_rules": (
        "List the email fetch rules: bank, sender, subject, folder, source_id, "
        "email_kind and enabled. The email poll reads mail that a rule matches."
    ),
    "create_fetch_rule": (
        "Create an email fetch rule. A rule with a source_id takes the provider "
        "of that source. Leave email_kind out to let the pipeline detect it."
    ),
    "update_fetch_rule": (
        "Change the fields of a fetch rule. Fields that are left out stay. Null "
        "clears sender, subject, folder, source_id or email_kind. Set enabled "
        "false to stop the poll from using the rule."
    ),
    "delete_fetch_rule": (
        "Delete a fetch rule. By default it is a dry run that only checks the "
        "rule_id; set dry_run false to delete."
    ),
    "start_email_poll": (
        "Fetch new bank emails now instead of at the next scheduled poll. "
        "started is false when a poll already runs."
    ),
    "reparse_failed": (
        "Read every failed item of one source again with the current parsers: "
        "emails, sms, or statements (failed emails with a statement PDF). "
        "Returns the counts."
    ),
    "list_manual_items": (
        "List the manual assets and liabilities (property, EPF/PPF, gold, cash, "
        "loans) with their dated values, newest first. Each value has a "
        "snapshot_id."
    ),
    "create_manual_item": (
        "Create a manual asset or liability with its first value. value is a "
        'decimal string in INR, such as "150000.00".'
    ),
    "record_manual_value": (
        "Record the value of a manual item on a date. A value on the same date "
        "is replaced."
    ),
    "deactivate_manual_item": (
        "Hide a manual item from the net worth. Its values stay."
    ),
    "edit_manual_value": (
        "Change the value and the date of one recorded value (snapshot_id). "
        "A date that already has a value is refused."
    ),
    "delete_manual_value": (
        "Delete one recorded value (snapshot_id). By default it is a dry run "
        "that only checks the id; set dry_run false to delete."
    ),
    "delete_statement": (
        "Delete one stored cc or bank statement and its PDF, for example a "
        "duplicate copy. Its transactions stay but lose the link. By default "
        "it is a dry run that only counts them; set dry_run false to delete."
    ),
}


class McpModel(BaseModel):
    """A protocol object, written with the camelCase names of the MCP schema."""

    model_config = ConfigDict(
        alias_generator=to_camel, validate_by_name=True, serialize_by_alias=True
    )


class ToolAnnotations(McpModel):
    """The behaviour hints of a tool. The defaults are those of a read.

    Attributes:
        read_only_hint: The tool changes nothing.
        destructive_hint: The tool can delete or overwrite data.
        idempotent_hint: A repeated call has no further effect.
        open_world_hint: The tool reaches outside systems.
    """

    read_only_hint: bool = True
    destructive_hint: bool = False
    idempotent_hint: bool = True
    open_world_hint: bool = False


# The write tools. Marking a bill overwrites its paid state and stops its
# reminders. A settle adds a credit, and a repeat adds none.
TOOL_ANNOTATIONS = {
    "set_card_bill_status": ToolAnnotations(
        read_only_hint=False, destructive_hint=True
    ),
    "settle_card_payment": ToolAnnotations(read_only_hint=False),
    "pair_self_transfer": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "create_account": ToolAnnotations(read_only_hint=False, idempotent_hint=False),
    "update_account": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "delete_account": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "add_card": ToolAnnotations(read_only_hint=False),
    "update_card": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "delete_card": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "list_fetch_rules": ToolAnnotations(read_only_hint=True),
    "create_fetch_rule": ToolAnnotations(read_only_hint=False, idempotent_hint=False),
    "update_fetch_rule": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "delete_fetch_rule": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "start_email_poll": ToolAnnotations(read_only_hint=False),
    "reparse_failed": ToolAnnotations(read_only_hint=False),
    "list_manual_items": ToolAnnotations(read_only_hint=True),
    "create_manual_item": ToolAnnotations(read_only_hint=False, idempotent_hint=False),
    "record_manual_value": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "deactivate_manual_item": ToolAnnotations(
        read_only_hint=False, destructive_hint=True
    ),
    "edit_manual_value": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "delete_manual_value": ToolAnnotations(read_only_hint=False, destructive_hint=True),
    "delete_statement": ToolAnnotations(read_only_hint=False, destructive_hint=True),
}


class McpTool(McpModel):
    """One entry of ``tools/list``.

    Attributes:
        name: The tool name.
        description: What the tool does.
        input_schema: The JSON schema of the arguments.
        output_schema: The JSON schema of ``structuredContent``, or None for a
            tool that returns text only.
        annotations: The behaviour hints.
    """

    name: str
    description: str
    input_schema: dict[str, JsonValue]
    output_schema: dict[str, JsonValue] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    annotations: ToolAnnotations = ToolAnnotations()


class ToolList(McpModel):
    """The result of ``tools/list``. There is one page, so no cursor."""

    tools: list[McpTool]


class TextContent(McpModel):
    """A text block of a tool result."""

    type: Literal["text"] = "text"
    text: str


class CallToolResult(McpModel):
    """The result of ``tools/call``.

    Attributes:
        content: The result as text, for clients that read only text.
        structured_content: The read result, for a tool with an output schema.
        is_error: The tool could not run with these arguments.
    """

    content: list[TextContent]
    structured_content: ToolResult | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    is_error: bool = False


class ServerInfo(McpModel):
    """The name and version of this server."""

    name: str = SERVER_NAME
    version: str = SERVER_VERSION


class ToolsCapability(McpModel):
    """The tools capability. The tool list never changes while running."""

    list_changed: bool = False


class ServerCapabilities(McpModel):
    """The capabilities of this server: tools only."""

    tools: ToolsCapability = ToolsCapability()


class InitializeResult(McpModel):
    """The result of ``initialize``.

    Attributes:
        protocol_version: The agreed protocol version.
        capabilities: What this server offers.
        server_info: The server name and version.
        instructions: How to use the tools, with the category slugs.
    """

    protocol_version: str
    capabilities: ServerCapabilities = ServerCapabilities()
    server_info: ServerInfo = ServerInfo()
    instructions: str


class EmptyResult(McpModel):
    """The result of ``ping``."""


class JsonRpcRequest(BaseModel):
    """One JSON-RPC request or notification from the client.

    Attributes:
        jsonrpc: The JSON-RPC version.
        id: The request id, or None for a notification.
        method: The method name.
        params: The method parameters.
    """

    model_config = ConfigDict(extra="ignore")

    jsonrpc: Literal["2.0"]
    id: StrictInt | StrictStr | None = None
    method: str
    params: dict[str, JsonValue] | None = None


class CallToolParams(BaseModel):
    """The parameters of ``tools/call``.

    Attributes:
        name: The tool to call.
        arguments: The tool arguments.
    """

    model_config = ConfigDict(extra="ignore")

    name: str
    arguments: dict[str, JsonValue] | None = None


class JsonRpcError(BaseModel):
    """A JSON-RPC error object."""

    code: int
    message: str


class JsonRpcResponse(BaseModel):
    """One JSON-RPC reply: a result or an error, never both.

    Attributes:
        jsonrpc: The JSON-RPC version.
        id: The id of the request, or None when the request had no valid id.
        result: The method result.
        error: The error.
    """

    jsonrpc: Literal["2.0"] = "2.0"
    id: int | str | None
    result: InitializeResult | ToolList | CallToolResult | EmptyResult | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    error: JsonRpcError | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


async def handle_message(
    session: AsyncSession,
    message: JsonValue,
    *,
    fetch_service: PollTrigger | None = None,
) -> JsonRpcResponse | None:
    """Answer one JSON-RPC message.

    Args:
        session: The request session. A write tool commits on it.
        message: The decoded request body.
        fetch_service: The email fetch service, or None when it does not run.

    Returns:
        The reply, or None for a notification or a client response, which
        get no reply.
    """
    if not isinstance(message, dict):
        return error_response(None, INVALID_REQUEST, "send one JSON-RPC object")
    request_id = message.get("id")
    valid_id = isinstance(request_id, str) or (
        isinstance(request_id, int) and not isinstance(request_id, bool)
    )
    reply_id = request_id if valid_id else None
    if "method" not in message:
        # A client response. This server sends no requests, so it drops it.
        is_response = message.get("jsonrpc") == "2.0" and (
            ("result" in message) != ("error" in message)
        )
        if is_response and valid_id:
            return None
        return error_response(reply_id, INVALID_REQUEST, "invalid JSON-RPC message")
    if "id" in message and not valid_id:
        return error_response(
            None, INVALID_REQUEST, "the id must be a string or number"
        )
    try:
        request = JsonRpcRequest.model_validate(message)
    except ValidationError:
        return error_response(reply_id, INVALID_REQUEST, "invalid JSON-RPC request")
    if request.id is None:
        return None
    params = request.params or {}
    match request.method:
        case "initialize":
            asked = params.get("protocolVersion")
            version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            slugs = ", ".join(await get_active_slugs(session))
            result = InitializeResult(
                protocol_version=str(version),
                instructions=f"{INSTRUCTIONS}\nCategory slugs: {slugs}.",
            )
        case "ping":
            result = EmptyResult()
        case "tools/list":
            result = ToolList(tools=[_tool(name) for name in TOOL_MODELS])
        case "tools/call":
            try:
                call_params = CallToolParams.model_validate(params)
            except ValidationError:
                return error_response(request.id, INVALID_PARAMS, "invalid params")
            if call_params.name not in TOOL_MODELS:
                return error_response(
                    request.id, INVALID_PARAMS, f"unknown tool: {call_params.name}"
                )
            result = await call_tool(
                session,
                call_params.name,
                call_params.arguments or {},
                fetch_service=fetch_service,
            )
        case _:
            return error_response(
                request.id, METHOD_NOT_FOUND, f"method not found: {request.method}"
            )
    return JsonRpcResponse(id=request.id, result=result)


def error_response(
    request_id: int | str | None, code: int, message: str
) -> JsonRpcResponse:
    """Build a JSON-RPC error reply.

    Args:
        request_id: The id of the request, or None when it had no valid id.
        code: The JSON-RPC error code.
        message: What went wrong.

    Returns:
        The error reply.
    """
    return JsonRpcResponse(
        id=request_id, error=JsonRpcError(code=code, message=message)
    )


async def call_tool(
    session: AsyncSession,
    name: str,
    arguments: dict[str, JsonValue],
    *,
    fetch_service: PollTrigger | None = None,
) -> CallToolResult:
    """Run one tool. Bad arguments are a tool error that the model can fix.

    Args:
        session: The request session.
        name: A tool name from ``TOOL_MODELS``.
        arguments: The tool arguments, without the tool name.
        fetch_service: The email fetch service, or None when it does not run.

    Returns:
        The tool result: the redacted rows of a read, the text of a report, or
        the payment state of a card bill after a card tool.
    """
    if "name" in arguments:
        return _tool_error("invalid arguments: name is the tool, not an argument")
    try:
        call = CALL_ADAPTER.validate_python({**arguments, "name": name})
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
            for error in exc.errors(include_url=False)
        )
        return _tool_error(f"invalid arguments: {problems}")
    tokens = get_redact_name_tokens()
    match call:
        case ListCardPayments() | SetCardBillStatus() | SettleCardPayment():
            return await _card_tool(session, call, tokens)
        case ListSelfTransferPairs():
            return await _pair_list(session, tokens)
        case PairSelfTransfer(leg_id=leg_id, candidate_id=candidate_id):
            result = await confirm_transfer_pair(session, leg_id, candidate_id)
            if result.error:
                return _tool_error(result.error)
            return CallToolResult(content=[TextContent(text=result.status)])
        case (
            CreateAccount()
            | UpdateAccount()
            | DeleteAccount()
            | AddCard()
            | UpdateCard()
            | DeleteCard()
        ):
            return await _account_tool(session, call, tokens)
        case (
            ListFetchRules() | CreateFetchRule() | UpdateFetchRule() | DeleteFetchRule()
        ):
            return await _rule_tool(session, call)
        case StartEmailPoll() | ReparseFailed():
            return await _ops_tool(session, call, fetch_service)
        case (
            ListManualItems()
            | CreateManualItem()
            | RecordManualValue()
            | DeactivateManualItem()
            | EditManualValue()
            | DeleteManualValue()
        ):
            return await _manual_tool(session, call, tokens)
        case DeleteStatement(kind=kind, statement_id=statement_id, dry_run=dry_run):
            unlinked = await delete_statement(
                session, kind, statement_id, dry_run=dry_run
            )
            if unlinked is None:
                return _tool_error(f"No {kind} statement has that statement_id.")
            outcome = {"deleted": not dry_run, "unlinked_transactions": unlinked}
            return CallToolResult(content=[TextContent(text=json.dumps(outcome))])
        case ListTransactions():
            try:
                rows = await read_transactions(session, call)
            except MutationRejected as exc:
                return _tool_error(str(exc))
            read = ToolResult(
                tool=name, items=rows, hint=None if rows else EMPTY_LIST_HINT
            )
        case ListAccounts():
            read = ToolResult(tool=name, items=await dispatch_read(session, call))
        case ListReceivables():
            receivables = await dispatch_read(session, call)
            read = ToolResult(
                tool=name,
                items=[
                    item.model_copy(
                        update={
                            "person": _redact(item.person, tokens),
                            "note": item.note and _redact(item.note, tokens),
                        }
                    )
                    for item in receivables
                    if isinstance(item, ReceivableRead)
                ],
            )
        case _:
            # No links: a link query can hold a name that redaction cannot see.
            match await render_report(session, call, base_url=""):
                case Answer(text=text):
                    plain = "\n".join(
                        _redact(html.unescape(HTML_TAG.sub("", line)), tokens)
                        for line in text.splitlines()
                    )
                    return CallToolResult(content=[TextContent(text=plain)])
                case error:
                    return _tool_error(error.message)
    return CallToolResult(
        content=[TextContent(text=read.model_dump_json())],
        structured_content=read,
    )


async def _card_tool(
    session: AsyncSession,
    call: ListCardPayments | SetCardBillStatus | SettleCardPayment,
    tokens: tuple[str, ...],
) -> CallToolResult:
    """Run a card bill tool and return the payment state of the bill.

    Args:
        session: The request session.
        call: The card bill tool call.
        tokens: The names to hide.

    Returns:
        The payment state as JSON text, or a tool error.
    """
    match call:
        case ListCardPayments(account_id=account_id):
            statement_id = await session.scalar(
                select(StatementUpload.id).where(
                    StatementUpload.account_id == account_id,
                    StatementUpload.is_active.is_(True),
                )
            )
            if statement_id is None:
                return _tool_error(
                    "That account has no current card bill. list_accounts gives "
                    "the credit card account ids."
                )
        case SetCardBillStatus(statement_id=statement_id, status=status):
            match await set_statement_payment_status(
                session,
                statement_id,
                "mark_paid" if status == "paid" else "mark_unpaid",
            ):
                case "not_found":
                    return _tool_error("No card bill has that statement_id.")
                case "replaced":
                    return _tool_error("A newer statement replaced that bill.")
        case SettleCardPayment(statement_id=statement_id, sms_id=sms_id):
            result = await settle_provisional_payment(session, statement_id, sms_id)
            if result.error:
                return _tool_error(_redact(result.error, tokens))
    payments = await statement_payments(session, statement_id)
    if payments is None:
        return _tool_error("No card bill has that statement_id.")
    # Other tools show no card number. The last four digits tell cards apart.
    shown = payments.model_copy(
        update={
            "pending": [
                row.model_copy(update={"card_mask": row.card_mask[-4:]})
                for row in payments.pending
            ],
            "settled": [
                row.model_copy(
                    update={"counterparty": _redact(row.counterparty, tokens)}
                )
                for row in payments.settled
            ],
        }
    )
    return CallToolResult(content=[TextContent(text=shown.model_dump_json())])


async def _pair_list(session: AsyncSession, tokens: tuple[str, ...]) -> CallToolResult:
    """List the self-transfer pair suggestions with names hidden.

    Args:
        session: The request session.
        tokens: The names to hide.

    Returns:
        The suggestions as JSON text.
    """

    def row(txn: TransactionRead) -> PairRow:
        """Project one row and hide the names in its counterparty.

        Args:
            txn: The row to project.

        Returns:
            The row with only the fields that the tool shows.
        """
        return PairRow.model_validate(
            {
                **txn.model_dump(include=set(PairRow.model_fields)),
                "counterparty": txn.counterparty and _redact(txn.counterparty, tokens),
            }
        )

    shown = [
        PairSuggestion(leg=row(s.leg), candidates=[row(c) for c in s.candidates])
        for s in await suggest_transfer_pairs(session)
    ]
    return CallToolResult(
        content=[
            TextContent(
                text=TypeAdapter(list[PairSuggestion]).dump_json(shown).decode()
            )
        ]
    )


async def _account_tool(
    session: AsyncSession,
    call: CreateAccount
    | UpdateAccount
    | DeleteAccount
    | AddCard
    | UpdateCard
    | DeleteCard,
    tokens: tuple[str, ...],
) -> CallToolResult:
    """Run an account or card tool.

    Args:
        session: The request session.
        call: The account or card tool call.
        tokens: The names to hide.

    Returns:
        The account after the write, the delete counts, or a tool error.
    """
    match call:
        case DeleteAccount(account_id=account_id, dry_run=dry_run):
            links = await delete_account(session, account_id, dry_run=dry_run)
            if links and links.blocks_delete and not dry_run:
                return _tool_error(
                    "The account has statements or balance snapshots. It stays."
                )
            return _delete_result(links and links._asdict(), dry_run, "account")
        case DeleteCard(account_id=account_id, card_id=card_id, dry_run=dry_run):
            unlinked = await delete_card(session, account_id, card_id, dry_run=dry_run)
            counts = None if unlinked is None else {"unlinked_transactions": unlinked}
            return _delete_result(counts, dry_run, "card of that account")
        case _:
            written = await _write_account(session, call)
    if isinstance(written, str):
        return _tool_error(written)
    account = await get_account_detail(session, written)
    if account is None:
        return _tool_error("No account has that account_id.")
    shown = account.model_copy(
        update={
            "label": _redact(account.label, tokens),
            "cards": [
                card.model_copy(
                    update={"label": card.label and _redact(card.label, tokens)}
                )
                for card in account.cards
            ],
        }
    )
    return CallToolResult(content=[TextContent(text=shown.model_dump_json())])


async def _write_account(
    session: AsyncSession, call: CreateAccount | UpdateAccount | AddCard | UpdateCard
) -> int | str:
    """Create or change an account or card.

    Args:
        session: The request session.
        call: The write tool call.

    Returns:
        The ID of the account, or the error for the model.
    """
    missing = "No account or card has that id. list_accounts gives the ids."
    changes = call.model_dump(
        exclude_unset=True, exclude={"name", "account_id", "card_id"}
    )
    # Null clears the account number. No other field can be empty.
    if nulls := sorted(
        k for k, v in changes.items() if v is None and k != "account_number"
    ):
        return f"These fields cannot be null: {', '.join(nulls)}."
    match call:
        case CreateAccount():
            account = await create_account(
                session,
                bank=call.bank,
                label=call.label,
                account_type=call.type,
                account_number=call.account_number,
            )
            return account.id
        case UpdateAccount(account_id=account_id):
            account = await session.get(Account, account_id)
            if account is None:
                return missing
            await update_account(session, account, cast(AccountChanges, changes))
            return account_id
        case AddCard(account_id=account_id):
            try:
                card = await add_card(
                    session,
                    account_id,
                    card_mask=call.card_mask,
                    label=call.label,
                    is_primary=call.is_primary,
                    is_family=call.is_family,
                )
            except IntegrityError:
                await session.rollback()
                return "The account already has a card with that mask."
            return missing if card is None else account_id
        case UpdateCard(account_id=account_id, card_id=card_id):
            card = await update_card(
                session, account_id, card_id, cast(CardChanges, changes)
            )
            return missing if card is None else account_id


def _delete_result(
    counts: dict[str, int] | None, dry_run: bool, what: str
) -> CallToolResult:
    """Report a delete, or a tool error when the row does not exist.

    Args:
        counts: The rows that point at the deleted row, or None.
        dry_run: True when nothing changed.
        what: The name of the row for the error.

    Returns:
        The delete counts as JSON text, or a tool error.
    """
    if counts is None:
        return _tool_error(f"No {what} has that id. list_accounts gives the ids.")
    outcome = {"deleted": not dry_run, **counts}
    return CallToolResult(content=[TextContent(text=json.dumps(outcome))])


async def _rule_tool(session: AsyncSession, call: RuleCall) -> CallToolResult:
    """Run a fetch rule tool.

    Args:
        session: The request session.
        call: The rule tool call.

    Returns:
        The rules, the rule after the write, the delete result, or a tool error.
    """
    missing = "No fetch rule has that rule_id. list_fetch_rules gives the ids."
    changes = call.model_dump(
        exclude_unset=True, exclude={"name", "rule_id", "dry_run"}
    )
    # Null clears an optional filter. bank and enabled cannot be empty.
    if nulls := sorted(
        k for k in ("bank", "enabled") if k in changes and changes[k] is None
    ):
        return _tool_error(f"These fields cannot be null: {', '.join(nulls)}.")
    source_id = changes.get("source_id")
    if source_id is not None and await session.get(EmailSource, source_id) is None:
        return _tool_error("No email source has that source_id.")
    match call:
        case ListFetchRules():
            rows = await session.scalars(select(FetchRule).order_by(FetchRule.id))
            rules = [
                RuleRead.model_validate(row).model_dump(mode="json") for row in rows
            ]
            return CallToolResult(
                content=[TextContent(text=json.dumps({"items": rules}))]
            )
        case DeleteFetchRule(rule_id=rule_id, dry_run=dry_run):
            if not await fetch_config.delete_rule(session, rule_id, dry_run=dry_run):
                return _tool_error(missing)
            return CallToolResult(
                content=[TextContent(text=json.dumps({"deleted": not dry_run}))]
            )
        case CreateFetchRule():
            rule = await fetch_config.create_rule(
                session, cast(fetch_config.RuleChanges, changes)
            )
        case UpdateFetchRule(rule_id=rule_id):
            rule = await fetch_config.update_rule(
                session, rule_id, cast(fetch_config.RuleChanges, changes)
            )
            if rule is None:
                return _tool_error(missing)
    shown = RuleRead.model_validate(rule).model_dump_json()
    return CallToolResult(content=[TextContent(text=shown)])


async def _ops_tool(
    session: AsyncSession,
    call: StartEmailPoll | ReparseFailed,
    fetch_service: PollTrigger | None,
) -> CallToolResult:
    """Start a poll or reparse the failed items of one source.

    Args:
        session: The request session.
        call: The ops tool call.
        fetch_service: The email fetch service, or None when it does not run.

    Returns:
        The outcome as JSON text: whether a poll started, or the counts.
    """
    # The bulk reparse lives in the web routes. A top-level import would
    # load the web package with this module.
    from financial_dashboard.web.emails import reparse_all_failed
    from financial_dashboard.web.sms import reparse_all_failed_sms

    match call:
        case StartEmailPoll():
            started = fetch_service is not None and await fetch_service.trigger_poll()
            text = json.dumps({"started": started})
        case ReparseFailed(source="emails"):
            text = (await reparse_all_failed(session)).model_dump_json()
        case ReparseFailed(source="sms"):
            text = (await reparse_all_failed_sms(session)).model_dump_json()
        case ReparseFailed():
            processed = await reprocess_failed_statement_emails(session)
            text = json.dumps({"processed": processed})
    return CallToolResult(content=[TextContent(text=text)])


async def _manual_tool(
    session: AsyncSession, call: ManualCall, tokens: tuple[str, ...]
) -> CallToolResult:
    """Run a manual item tool. The session commits after a write.

    Args:
        session: The request session.
        call: The manual item tool call.
        tokens: The names to hide.

    Returns:
        The items, the item after the write, the delete result, or a tool error.
    """
    item_id = await _write_manual(session, call)
    if isinstance(item_id, str):
        return _tool_error(item_id)
    if isinstance(call, DeleteManualValue):
        outcome = {"deleted": not call.dry_run}
        return CallToolResult(content=[TextContent(text=json.dumps(outcome))])
    items = await manual_items.list_item_views(session, item_id)
    shown = [
        item.model_copy(
            update={
                "name": _redact_lines(item.name, tokens),
                "notes": item.notes and _redact_lines(item.notes, tokens),
            }
        ).model_dump(mode="json")
        for item in items
    ]
    if isinstance(call, ListManualItems):
        return CallToolResult(content=[TextContent(text=json.dumps({"items": shown}))])
    return CallToolResult(content=[TextContent(text=json.dumps(shown[0]))])


async def _write_manual(session: AsyncSession, call: ManualCall) -> int | None | str:
    """Run the write of a manual item tool and commit it.

    Args:
        session: The request session.
        call: The manual item tool call.

    Returns:
        The ID of the item to show, None to show every item, or the error for
        the model.
    """
    missing_item = "No manual item has that item_id. list_manual_items gives them."
    match call:
        case ListManualItems():
            return None
        case EditManualValue() | DeleteManualValue():
            item_id = await _write_manual_value(session, call)
            if isinstance(item_id, str):
                return item_id
            if isinstance(call, DeleteManualValue) and call.dry_run:
                return None
        case CreateManualItem():
            item = await manual_items.create_item(
                session,
                name=call.item_name,
                kind=call.kind,
                category=call.category,
                value=Decimal(call.value),
                as_of_date=call.as_of_date,
                notes=call.notes,
            )
            item_id = item.id
        case RecordManualValue(item_id=item_id):
            try:
                await manual_items.update_value(
                    session,
                    item_id=item_id,
                    value=Decimal(call.value),
                    as_of_date=call.as_of_date,
                )
            except ValueError:
                return missing_item
        case DeactivateManualItem(item_id=item_id):
            if not await manual_items.deactivate(session, item_id=item_id):
                return missing_item
    await session.commit()
    return item_id


async def _write_manual_value(
    session: AsyncSession, call: EditManualValue | DeleteManualValue
) -> int | None | str:
    """Change or delete one recorded value. The caller commits.

    Args:
        session: The request session.
        call: The edit or delete tool call.

    Returns:
        The ID of the item after an edit, None after a delete, or the error for
        the model.
    """
    if not await manual_items.is_manual_snapshot(session, call.snapshot_id):
        return "No manual value has that snapshot_id. list_manual_items gives them."
    if isinstance(call, DeleteManualValue):
        if not call.dry_run:
            await manual_items.delete_snapshot(session, snapshot_id=call.snapshot_id)
        return None
    try:
        snapshot = await manual_items.edit_snapshot(
            session,
            snapshot_id=call.snapshot_id,
            value=Decimal(call.value),
            as_of_date=call.as_of_date,
        )
    except ValueError as exc:
        await session.rollback()
        return str(exc)
    return snapshot.manual_item_id


def _redact_lines(text: str, tokens: tuple[str, ...]) -> str:
    """Hide names and numbers in each line of a text that can span lines.

    Args:
        text: The text.
        tokens: The names to hide.

    Returns:
        The text with the same line breaks.
    """
    return "\n".join(_redact(line, tokens) for line in text.splitlines())


def _redact(text: str, tokens: tuple[str, ...]) -> str:
    """Hide configured names, long numbers, phone numbers and PANs in one line.

    Redact one line at a time: the name rule joins nearby markers, and across
    lines it would merge two report rows into one.
    """
    return redact_names(redact_pii(PAN.sub("[redacted-pan]", text)), tokens)


def _tool(name: str) -> McpTool:
    """Describe one tool for ``tools/list``.

    The input schema is the contract model's schema without the tool name,
    which MCP sends apart from the arguments.
    """
    schema = TOOL_MODELS[name].model_json_schema()
    properties = schema.get("properties", {})
    properties.pop("name", None)
    required = [field for field in schema.get("required", []) if field != "name"]
    input_schema = {
        **{
            key: value
            for key, value in schema.items()
            if key not in ("title", "description", "required")
        },
        "type": "object",
        "properties": properties,
        **({"required": required} if required else {}),
    }
    return McpTool(
        name=name,
        description=TOOL_DESCRIPTIONS[name],
        annotations=TOOL_ANNOTATIONS.get(name, ToolAnnotations()),
        input_schema=input_schema,
        output_schema=(
            ToolResult.model_json_schema(mode="serialization")
            if TOOL_MODELS[name] in READ_TOOLS
            else None
        ),
    )


def _tool_error(message: str) -> CallToolResult:
    """Return a tool error that the model reads and can act on."""
    return CallToolResult(content=[TextContent(text=message)], is_error=True)
