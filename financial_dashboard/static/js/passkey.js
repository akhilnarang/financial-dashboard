// Passkey sign-in and enrollment. The server sends WebAuthn options as JSON
// with base64url fields, and reads the credential back in the same form.

function b64uToBuf(value) {
    const b64 = value.replace(/-/g, '+').replace(/_/g, '/');
    const bin = atob(b64 + '='.repeat((4 - (b64.length % 4)) % 4));
    return Uint8Array.from(bin, (c) => c.charCodeAt(0)).buffer;
}

function bufToB64u(buf) {
    let bin = '';
    new Uint8Array(buf).forEach((b) => { bin += String.fromCharCode(b); });
    return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

async function postJSON(url, body) {
    const response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify(body || {}),
    });
    if (!response.ok) throw new Error('The passkey check failed.');
    return response.json();
}

function credentialJSON(cred) {
    const r = cred.response;
    const response = { clientDataJSON: bufToB64u(r.clientDataJSON) };
    if (r.attestationObject) {
        response.attestationObject = bufToB64u(r.attestationObject);
        response.transports = r.getTransports ? r.getTransports() : [];
    } else {
        response.authenticatorData = bufToB64u(r.authenticatorData);
        response.signature = bufToB64u(r.signature);
        if (r.userHandle) response.userHandle = bufToB64u(r.userHandle);
    }
    return {
        id: cred.id,
        rawId: bufToB64u(cred.rawId),
        type: cred.type,
        response,
        clientExtensionResults: cred.getClientExtensionResults(),
        authenticatorAttachment: cred.authenticatorAttachment,
    };
}

async function passkeySignIn() {
    const o = await postJSON('/auth/login/options');
    const cred = await navigator.credentials.get({
        publicKey: {
            challenge: b64uToBuf(o.challenge),
            rpId: o.rpId,
            timeout: o.timeout,
            userVerification: o.userVerification,
            allowCredentials: (o.allowCredentials || []).map((c) => ({ ...c, id: b64uToBuf(c.id) })),
        },
    });
    await postJSON('/auth/login/verify', { credential: credentialJSON(cred) });
}

async function passkeyEnroll(code, name) {
    const o = await postJSON('/auth/enroll/options', code ? { code } : {});
    const cred = await navigator.credentials.create({
        publicKey: {
            ...o,
            challenge: b64uToBuf(o.challenge),
            user: { ...o.user, id: b64uToBuf(o.user.id) },
            excludeCredentials: (o.excludeCredentials || []).map((c) => ({ ...c, id: b64uToBuf(c.id) })),
        },
    });
    await postJSON('/auth/enroll/verify', { credential: credentialJSON(cred), name });
}

function bindPasskeyForm(form, action) {
    const status = form.querySelector('[data-status]');
    const button = form.querySelector('button');
    form.addEventListener('submit', async (event) => {
        event.preventDefault();
        button.disabled = true;
        status.textContent = '';
        try {
            await action(new FormData(form));
            window.location.assign(form.dataset.next || '/');
        } catch (err) {
            status.textContent = err.message || 'The passkey check failed.';
            button.disabled = false;
        }
    });
}

document.querySelectorAll('form[data-passkey="login"]').forEach((form) => {
    bindPasskeyForm(form, () => passkeySignIn());
});

document.querySelectorAll('form[data-passkey="enroll"]').forEach((form) => {
    const code = new URLSearchParams(location.hash.slice(1)).get('code');
    const input = form.querySelector('input[name="code"]');
    if (code && input) {
        input.value = code;
        form.querySelector('input[name="name"]').focus();
    }
    if (location.hash) history.replaceState(null, '', location.pathname + location.search);
    bindPasskeyForm(form, (data) => passkeyEnroll(data.get('code'), data.get('name')));
});
