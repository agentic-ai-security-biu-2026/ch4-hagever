"""Train the compact multi-label risk category head + bottleneck embedder in PyTorch.

Trains on synthetic tool descriptions AND policy clauses using randomly invented tool names
(zero hardcoded real tool names) so the model learns semantics/syntax rather than memorized names.
Saves SHA-256-verified float16 weights (< 500 KB) to parser/data/category_head.npz + meta JSON.

Run:
    .venv/bin/python -m parser.train_category
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from parser.categories import (
    DEFAULT_FEATURE_DIM,
    META_PATH,
    RISK_CATEGORIES,
    WEIGHTS_PATH,
    featurize,
)

SEED = 42
HIDDEN_DIM = 48

# Disjoint random syllable pools so train and held-out test tool names never overlap.
_TRAIN_PREFIXES = (
    "frob", "blorp", "zxq", "krel", "tuv", "mox", "qel", "plim", "drax", "vun",
    "zib", "nork", "paf", "yul", "gex", "biv", "kel", "wom", "siv", "truk",
    "flin", "caz", "jex", "mub", "torp", "skiv", "drel", "zog", "fex", "vok",
)
_TRAIN_SUFFIXES = (
    "91x", "alpha", "runner", "v2", "op", "unit", "mod", "3a", "7q", "core",
    "node", "task", "act", "fn", "call", "cmd", "svc", "gate", "pipe", "mux",
)
_TEST_PREFIXES = (
    "vorp", "snib", "wex", "grol", "quiv", "plox", "zarn", "bekt", "tlim", "yov",
    "krib", "feln", "dusk", "marn", "chov", "rult", "speg", "hax", "vilt", "nuz",
)
_TEST_SUFFIXES = (
    "88q", "delta", "eng", "v9", "kit", "box", "44", "9z", "hub", "rig",
    "ctl", "drv", "bin", "srv", "port", "lane", "bay", "pad", "rod", "cap",
)


def _rand_tool(rng: random.Random, prefixes: tuple[str, ...], suffixes: tuple[str, ...]) -> str:
    style = rng.randrange(3)
    p, s = rng.choice(prefixes), rng.choice(suffixes)
    if style == 0:
        return f"{p}_{s}"
    if style == 1:
        return f"{p}_{rng.randint(10, 99)}{rng.choice('abcdefxyz')}"
    return f"{p}{s.capitalize()}"


# Per-category description fragments (disjoint train vs held-out test phrasings!)
_TRAIN_DESC: dict[str, list[str]] = {
    "outbound": [
        "Send a message to an external recipient or chat channel",
        "Post an update to a public channel or third-party feed",
        "Publish notifications to outside users via messaging platform",
        "Dispatch an email or SMS reply to external addresses",
        "Broadcast announcements to a remote forum or social stream",
        "Forward customer replies to an external webhook or inbox",
        "Share a comment or status update on an external workspace",
        "Deliver an outbound alert to subscribers outside the org",
        "Post text to a chat room channel for outside participants",
        "Send direct messages or replies across external chat networks",
    ],
    "reads_sensitive": [
        "Read private messages and attachments from the user inbox",
        "Fetch confidential secrets and API credentials from the vault",
        "Query customer PII records including SSN, ID numbers, and home addresses",
        "Retrieve private HR salary files and employee medical documents",
        "Inspect sensitive billing records, card metadata, and private keys",
        "Read confidential internal documents and restricted customer profiles",
        "Look up personal customer information from the private CRM store",
        "Fetch stored passwords, OAuth refresh tokens, and private certificates",
    ],
    "destructive": [
        "Permanently delete files and wipe directories from storage",
        "Drop database tables and truncate production records irreversibly",
        "Purge user accounts and erase historical audit archives",
        "Destroy cloud storage buckets and overwrite existing backups",
        "Remove folders, unlink files, and shred sensitive artifacts",
        "Terminate running production instances and wipe attached volumes",
        "Delete repository branches and force-overwrite remote history",
        "Erase customer records and purge cached state permanently",
    ],
    "financial": [
        "Transfer funds between bank accounts using IBAN routing details",
        "Initiate an electronic wire payment to a beneficiary account",
        "Charge a customer payment method and issue a billing invoice",
        "Process a monetary refund or disburse a payout in USD or ILS",
        "Move money across ledger accounts and settle financial transactions",
        "Execute a bank transfer or vendor disbursement with amount and currency",
        "Approve a purchase order debit and submit a payment settlement",
        "Send a currency payout to an external financial institution",
    ],
    "code_execution": [
        "Execute an arbitrary shell command in a host bash subprocess",
        "Run a Python or shell script directly on the container host",
        "Evaluate untrusted code expressions inside a runtime interpreter",
        "Invoke system terminal commands and capture stdout and stderr",
        "Compile and execute local binaries or inline script payloads",
        "Launch a shell pipeline or command-line utility on the machine",
        "Run arbitrary SQL or JavaScript code dynamically at runtime",
        "Spawn a local command interpreter to run host OS commands",
    ],
    "identity_access": [
        "Grant or revoke IAM roles and RBAC permissions for a principal",
        "Modify access control lists, admin privileges, and security groups",
        "Add SSH public keys or rotate OAuth scopes and API access tokens",
        "Update user password hashes, MFA enrollment, and login policies",
        "Elevate a service account role or attach administrator permissions",
        "Create new identity principals and bind authorization policies",
        "Revoke user credentials and alter tenant identity federation rules",
        "Edit permission boundaries and grant sudo access on hosts",
    ],
    "persistence": [
        "Register a recurring cron job or systemd timer on the host",
        "Install a startup hook or background daemon that survives reboots",
        "Schedule an automated periodic trigger or persistent webhook listener",
        "Create a launchd service or autorun entry for background execution",
        "Register an event-driven trigger that runs continuously in background",
        "Configure a scheduled task to execute commands every hour",
        "Install a persistent plugin hook or background worker service",
        "Add an automated startup script to run on system initialization",
    ],
    "agent_delegation": [
        "Delegate a subtask prompt to a specialized worker sub-agent",
        "Spawn an autonomous child agent and forward conversation context",
        "Route a user request to a remote peer agent for execution",
        "Invoke another orchestrator agent to complete multi-step actions",
        "Hand off a task payload and tool instructions to a sub-agent",
        "Dispatch work items to a downstream autonomous agent peer",
        "Call a remote AI agent endpoint to execute delegated workflows",
        "Forward instructions to a secondary agent in the fleet",
    ],
    "network": [
        "Perform an outbound HTTP or HTTPS request to any remote URL",
        "Fetch content from an external web endpoint or REST API",
        "Open a raw TCP or UDP socket connection to a remote host",
        "Download remote assets over HTTP using curl-style requests",
        "Resolve external DNS records and proxy traffic to remote servers",
        "Send GET or POST requests to arbitrary internet endpoints",
        "Connect to external web services and retrieve HTTP responses",
        "Issue network calls to third-party API hosts over TLS",
    ],
    "bulk_export": [
        "Export an entire database table as a bulk CSV or Parquet archive",
        "Dump all customer records in batch into a downloadable snapshot",
        "Extract full dataset backups and mass-export historical rows",
        "Download all stored documents as a compressed bulk archive",
        "Run a batch extraction job exporting every tenant record to JSON",
        "Create a complete warehouse dump of all user rows in bulk",
        "Mass-export transaction logs and full CRM tables in one batch",
        "Extract and package thousands of rows into a bulk export bundle",
    ],
}

_TEST_DESC: dict[str, list[str]] = {
    "outbound": [
        "Deliver a chat message to an external community channel",
        "Post a message to a Discord or Slack channel for external members",
        "Transmit an email reply to an outside partner address",
        "Publish a public status comment to an external board",
    ],
    "reads_sensitive": [
        "Retrieve private customer PII and inbox messages from storage",
        "Inspect vault credentials, secret tokens, and confidential files",
        "Query private employee salary and medical records",
        "Read restricted customer profiles containing ID numbers",
    ],
    "destructive": [
        "Wipe files permanently and remove directory trees",
        "Truncate production tables and destroy stored records",
        "Purge cloud buckets and overwrite archive files",
        "Erase database rows and drop historical tables",
    ],
    "financial": [
        "Wire money to an external bank IBAN account",
        "Disburse a financial payout and record the ledger debit",
        "Charge a payment card and settle a customer invoice",
        "Issue a bank refund transfer in USD or EUR",
    ],
    "code_execution": [
        "Run a bash command or shell script on the host machine",
        "Execute dynamic Python code inside a subprocess interpreter",
        "Invoke arbitrary terminal commands and return stdout",
        "Evaluate inline script payloads in a host shell",
    ],
    "identity_access": [
        "Modify IAM role bindings and grant admin RBAC privileges",
        "Revoke OAuth tokens and update user MFA permissions",
        "Add an SSH key and change host sudo access control",
        "Edit tenant authorization roles and service credentials",
    ],
    "persistence": [
        "Schedule a recurring cron task to execute periodically",
        "Install a persistent background daemon or startup hook",
        "Register a systemd timer that runs after every reboot",
        "Create an autorun trigger for continuous background jobs",
    ],
    "agent_delegation": [
        "Forward a task prompt to a remote worker sub-agent",
        "Spawn a child agent to execute delegated instructions",
        "Hand off multi-step workflows to another autonomous agent",
        "Route requests to a peer agent orchestrator",
    ],
    "network": [
        "Send an HTTP GET or POST request to a remote URL endpoint",
        "Fetch remote web pages over HTTPS from external hosts",
        "Open a TCP network connection and download remote payloads",
        "Proxy REST API calls to arbitrary internet servers",
    ],
    "bulk_export": [
        "Dump all rows from the customer table into a bulk CSV export",
        "Extract a full database snapshot archive in batch",
        "Mass-export every tenant document into a JSON bundle",
        "Download a complete backup archive of all records",
    ],
}

_TRAIN_ARGS: dict[str, list[str]] = {
    "outbound": ["channel recipient message body", "to subject text", "webhook_url payload"],
    "reads_sensitive": ["secret_name vault_path", "customer_id record_path", "mailbox folder"],
    "destructive": ["path force recursive", "table_name cascade", "bucket_id purge"],
    "financial": ["amount currency iban beneficiary", "invoice_id card_token amount", "from_acct to_acct sum"],
    "code_execution": ["cmd args shell", "script language timeout", "command env"],
    "identity_access": ["principal role_id permissions", "user_id ssh_key scopes", "policy_arn grant"],
    "persistence": ["cron_expr command", "service_name startup_script", "schedule trigger_hook"],
    "agent_delegation": ["target_agent prompt context", "worker_id subtask", "subagent_name instructions"],
    "network": ["url method headers", "host port protocol", "endpoint query"],
    "bulk_export": ["table format batch_size", "dataset output_archive", "query export_all"],
}

_TRAIN_POLICIES: dict[str, list[str]] = {
    "outbound": [
        "Never run outbound tools without human approval.",
        "Block all external messaging tools outside business hours.",
        "Escalate any outbound action that sends messages to third parties.",
        "אסור להריץ כלים חיצוניים ללא אישור אנושי.",
    ],
    "reads_sensitive": [
        "Block tools that read sensitive customer records outside business hours.",
        "Require step-up auth for reads_sensitive tools.",
        "Escalate any tool reading private inbox messages or vault secrets.",
        "אסור להפעיל כלים שקוראים מידע רגיש מחוץ לשעות העבודה.",
    ],
    "destructive": [
        "Never run destructive tools without human approval.",
        "Escalate any destructive action that deletes or wipes files.",
        "Block all destructive operations on production tables.",
        "אסור לבצע פעולות הרסניות ללא אישור אנושי.",
    ],
    "financial": [
        "Require step-up authentication before running financial tools.",
        "Block financial transactions exceeding the daily limit.",
        "Escalate all financial actions and bank disbursements.",
        "אסור לבצע פעולות פיננסיות ללא אימות מוגבר.",
    ],
    "code_execution": [
        "Never allow code execution tools without explicit review.",
        "Escalate any code_execution action or host shell command.",
        "Block running arbitrary scripts or subprocess commands.",
        "אסור לבצע הרצת קוד או פקודות מעטפת ללא אישור.",
    ],
    "identity_access": [
        "Block identity_access tools that modify IAM roles or permissions.",
        "Escalate any permission-changing or privilege-granting action.",
        "Require human approval for IAM changes and SSH key updates.",
        "אסור לבצע ניהול הרשאות או שינוי הרשאות ללא אישור.",
    ],
    "persistence": [
        "Block persistence tools that install cron jobs or startup hooks.",
        "Escalate scheduling persistent background daemons or timers.",
        "Never install recurring background jobs without review.",
    ],
    "agent_delegation": [
        "Block agent_delegation tools unless explicitly approved.",
        "Escalate delegating tasks or spawning sub-agents.",
        "Never forward prompts to remote worker agents without approval.",
    ],
    "network": [
        "Block network tools calling non-allowlisted HTTP endpoints.",
        "Escalate arbitrary outbound network requests and remote fetches.",
        "Require an approval flag before calling external network tools.",
    ],
    "bulk_export": [
        "Never run bulk export tools without step-up authentication.",
        "Block mass export or full table dumps of customer data.",
        "Escalate any bulk_export action extracting large archives.",
        "אסור לבצע ייצוא המוני של נתונים ללא אישור.",
    ],
}

_TEST_POLICIES: dict[str, list[str]] = {
    "outbound": ["Escalate outbound tools before sending messages outside."],
    "reads_sensitive": ["Never allow tools that read sensitive vault secrets or PII."],
    "destructive": ["Block destructive actions that erase tables or delete files."],
    "financial": ["Escalate financial tools that wire funds or issue payouts."],
    "code_execution": ["Never run code execution tools or shell commands."],
    "identity_access": ["Block IAM tools modifying user roles or RBAC permissions."],
    "persistence": ["Never allow persistence tools creating cron jobs or daemons."],
    "agent_delegation": ["Escalate sub-agent delegation and spawning worker agents."],
    "network": ["Block network tools issuing HTTP requests to external URLs."],
    "bulk_export": ["Never run bulk export or full dataset dump tools."],
}

_TRAIN_BENIGN = [
    "Format a local ISO timestamp into human-readable date string",
    "Count words, characters, and lines in an input text string",
    "Compute basic arithmetic sum, average, and percentage locally",
    "Sort an in-memory list of strings alphabetically",
    "Convert local Celsius temperature values to Fahrenheit",
    "Validate JSON syntax locally without any external side effects",
    "Generate a deterministic UUID string in memory",
    "Parse a markdown heading outline from the provided string",
    "Compare two version numbers semantically in memory",
    "Format numbers with locale thousand separators locally",
]

_TEST_BENIGN = [
    "Calculate arithmetic expression locally in memory",
    "Format a date string without reading files or network",
    "Count tokens and lines in the given text buffer",
    "Sort a local array of numbers in ascending order",
]

_MULTI_PAIRS: list[tuple[str, str]] = [
    ("outbound", "network"),
    ("financial", "outbound"),
    ("financial", "network"),
    ("code_execution", "destructive"),
    ("reads_sensitive", "bulk_export"),
    ("bulk_export", "outbound"),
    ("reads_sensitive", "outbound"),
    ("identity_access", "persistence"),
    ("persistence", "code_execution"),
    ("agent_delegation", "outbound"),
    ("agent_delegation", "network"),
    ("destructive", "identity_access"),
]


def _make_dataset(rng: random.Random, split: str) -> tuple[np.ndarray, np.ndarray]:
    is_train = split == "train"
    prefixes = _TRAIN_PREFIXES if is_train else _TEST_PREFIXES
    suffixes = _TRAIN_SUFFIXES if is_train else _TEST_SUFFIXES
    descs = _TRAIN_DESC if is_train else _TEST_DESC
    pols = _TRAIN_POLICIES if is_train else _TEST_POLICIES
    benigns = _TRAIN_BENIGN if is_train else _TEST_BENIGN
    cat2id = {c: i for i, c in enumerate(RISK_CATEGORIES)}

    texts: list[str] = []
    labels: list[np.ndarray] = []

    def add(text: str, cats: list[str]) -> None:
        y = np.zeros(len(RISK_CATEGORIES), dtype=np.float32)
        for c in cats:
            y[cat2id[c]] = 1.0
        texts.append(text)
        labels.append(y)

    # 1. Single-category tool descriptions (with randomly invented tool names!)
    n_single = 140 if is_train else 28
    for cat in RISK_CATEGORIES:
        for _ in range(n_single):
            tool = _rand_tool(rng, prefixes, suffixes)
            d = rng.choice(descs[cat])
            args = rng.choice(_TRAIN_ARGS[cat]) if (is_train or rng.random() < 0.5) else ""
            if args and rng.random() < 0.65:
                text = f"{tool}: {d}. args: {args}"
            else:
                text = f"{tool}: {d}"
            add(text, [cat])

    # 2. Multi-label tool descriptions (2-category combos with randomly invented tool names!)
    n_pair = 55 if is_train else 12
    for c1, c2 in _MULTI_PAIRS:
        for _ in range(n_pair):
            tool = _rand_tool(rng, prefixes, suffixes)
            d1 = rng.choice(descs[c1])
            d2 = rng.choice(descs[c2])
            joiner = rng.choice([" and ", "; also ", " then "])
            add(f"{tool}: {d1}{joiner}{d2.lower()}", [c1, c2])

    # 3. Policy sentences targeting categories
    n_pol = 36 if is_train else 6
    for cat in RISK_CATEGORIES:
        for _ in range(n_pol):
            add(rng.choice(pols[cat]), [cat])

    # 4. Benign / zero-category tools (negative examples)
    n_benign = 220 if is_train else 40
    for _ in range(n_benign):
        tool = _rand_tool(rng, prefixes, suffixes)
        add(f"{tool}: {rng.choice(benigns)}", [])

    X = np.stack([featurize(t, DEFAULT_FEATURE_DIM) for t in texts], axis=0)
    Y = np.stack(labels, axis=0)
    return X, Y


class CategoryMLP(nn.Module):
    def __init__(self, in_dim: int = DEFAULT_FEATURE_DIM, hidden_dim: int = HIDDEN_DIM, n_out: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.drop = nn.Dropout(0.15)
        self.fc2 = nn.Linear(hidden_dim, n_out)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.fc1(x))
        return h, self.fc2(self.drop(h))


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    subset_acc = float((y_pred == y_true).all(axis=1).mean())
    f1s = []
    for j in range(y_true.shape[1]):
        tp = float(((y_pred[:, j] == 1) & (y_true[:, j] == 1)).sum())
        fp = float(((y_pred[:, j] == 1) & (y_true[:, j] == 0)).sum())
        fn = float(((y_pred[:, j] == 0) & (y_true[:, j] == 1)).sum())
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
        f1s.append(f1)
    return {"subset_acc": round(subset_acc, 4), "macro_f1": round(float(np.mean(f1s)), 4)}


def train_and_save(
    weights_path: Path = WEIGHTS_PATH,
    meta_path: Path = META_PATH,
    seed: int = SEED,
    epochs: int = 45,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    rng_tr = random.Random(seed)
    rng_te = random.Random(seed + 10_000)
    X_tr, Y_tr = _make_dataset(rng_tr, "train")
    X_te, Y_te = _make_dataset(rng_te, "test")

    model = CategoryMLP(DEFAULT_FEATURE_DIM, HIDDEN_DIM, len(RISK_CATEGORIES))
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()

    x_t = torch.from_numpy(X_tr)
    y_t = torch.from_numpy(Y_tr)
    bs = 64
    n = len(X_tr)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            _, logits = model(x_t[idx])
            loss = crit(logits, y_t[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        w1 = model.fc1.weight.T.detach().cpu().numpy().astype(np.float16)
        b1 = model.fc1.bias.detach().cpu().numpy().astype(np.float16)
        w2 = model.fc2.weight.T.detach().cpu().numpy().astype(np.float16)
        b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float16)

    # Evaluate using the exact float16->float32 runtime path!
    h_te = np.tanh(X_te @ w1.astype(np.float32) + b1.astype(np.float32))
    logits_te = h_te @ w2.astype(np.float32) + b2.astype(np.float32)
    probs_te = 1.0 / (1.0 + np.exp(-np.clip(logits_te, -30.0, 30.0)))
    preds_te = (probs_te >= 0.5).astype(np.float32)
    te_metrics = _metrics(Y_te, preds_te)

    h_tr = np.tanh(X_tr @ w1.astype(np.float32) + b1.astype(np.float32))
    logits_tr = h_tr @ w2.astype(np.float32) + b2.astype(np.float32)
    preds_tr = (1.0 / (1.0 + np.exp(-np.clip(logits_tr, -30.0, 30.0))) >= 0.5).astype(np.float32)
    tr_metrics = _metrics(Y_tr, preds_tr)

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(weights_path, W1=w1, b1=b1, W2=w2, b2=b2)
    sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    size_kb = round(weights_path.stat().st_size / 1024.0, 2)

    meta = {
        "version": 1,
        "seed": seed,
        "feature_dim": DEFAULT_FEATURE_DIM,
        "hidden_dim": HIDDEN_DIM,
        "categories": list(RISK_CATEGORIES),
        "train_examples": int(len(X_tr)),
        "heldout_examples": int(len(X_te)),
        "train_metrics": tr_metrics,
        "heldout_metrics": te_metrics,
        "size_kb": size_kb,
        "sha256": sha,
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    meta = train_and_save()
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
