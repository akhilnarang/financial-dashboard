"""PDF adapters over sibling parser packages.

One call in, ``ParsedStatement`` out. Used by the CC and bank statement
pipelines. Everything else (amount/date format helpers, parser types,
exceptions) lives in the sibling packages or in the statement services.
"""

from pathlib import Path
from importlib import import_module
from typing import TYPE_CHECKING

from bank_statement_parser.extractor import extract_raw_pdf as _extract_bank_pdf
from bank_statement_parser.models import ParsedBankStatement
from bank_statement_parser.parsers.factory import (
    get_parser as _get_bank_statement_parser,
)
from cc_parser.extractor import extract_raw_pdf as _extract_cc_pdf
from cc_parser.parsers.models import ParsedStatement
from cc_parser.parsers.factory import get_parser as _get_cc_parser
from cc_parser.parsers.registry import PARSER_REGISTRY as _CC_PARSER_REGISTRY

if TYPE_CHECKING:
    from cas_parser.models import CasStatement

CC_AUTO_BANK = "auto"
CC_GENERIC_BANK = "generic"


def parse_cc_statement_pdf(
    pdf_path: Path, password: str | None = None, bank: str = CC_AUTO_BANK
) -> ParsedStatement:
    """Parse a credit card statement PDF with cc-parser.

    An explicit bank must have its own cc-parser profile. The generic
    profile reads the wrong rows and stamps them ``bank="generic"``, so an
    explicit bank without a profile is refused.

    Args:
        pdf_path: The statement PDF.
        password: The PDF password, if the PDF is encrypted.
        bank: The bank slug in any case, or ``"auto"`` to detect it.

    Returns:
        The cc-parser ``ParsedStatement``.

    Raises:
        ValueError: The bank has no cc-parser profile.
    """
    slug = bank.strip().lower()
    if slug != CC_AUTO_BANK and (
        slug == CC_GENERIC_BANK or slug not in _CC_PARSER_REGISTRY
    ):
        raise ValueError(f"No credit card statement parser for bank {bank!r}")
    raw_data = _extract_cc_pdf(pdf_path, include_blocks=True, password=password or None)
    parser = _get_cc_parser(slug, raw_data)
    return parser.parse(raw_data)


def parse_bank_statement_pdf(
    pdf_path: Path, bank: str, password: str | None = None
) -> ParsedBankStatement:
    """Parse a bank account statement PDF with bank-statement-parser.

    Args:
        pdf_path: The statement PDF.
        bank: The bank slug in any case.
        password: The PDF password, if the PDF is encrypted.

    Returns:
        The bank-statement-parser ``ParsedBankStatement``.

    Raises:
        ValueError: The bank has no bank-statement-parser profile.
    """
    parser = _get_bank_statement_parser(bank.strip().lower())
    raw_data = _extract_bank_pdf(
        pdf_path, include_blocks=False, password=password or None
    )
    return parser.parse(raw_data)


def cas_pdf_is_encrypted(pdf_path: Path) -> bool:
    """Tell if a CAS PDF needs a password.

    Args:
        pdf_path: The path of the PDF.

    Returns:
        True when the PDF is encrypted.
    """
    extractor = import_module("cas_parser.extractor")
    return bool(extractor.is_pdf_encrypted(pdf_path))


def parse_cas_pdf(pdf_path: Path, password: str | None = None) -> CasStatement:
    """Parse a depository consolidated account statement PDF.

    The function detects the depository from the PDF and uses its parser. It tries the
    password as given and in upper case.

    Args:
        pdf_path: The path of the PDF.
        password: The password of the PDF, or None for an unprotected file.

    Returns:
        The parsed statement.
    """
    extractor = import_module("cas_parser.extractor")
    factory = import_module("cas_parser.parsers.factory")

    candidates = None
    if password:
        candidates = list(dict.fromkeys([password, password.upper()]))
    raw_data = extractor.extract_raw_pdf(pdf_path, passwords=candidates)
    return factory.get_parser(factory.detect_source(raw_data)).parse(raw_data)
