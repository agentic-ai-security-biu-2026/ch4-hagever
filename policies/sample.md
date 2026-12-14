# Sample policies (edit / replace)

Use these as starting points. Tie them to your [SCENARIO.md](../SCENARIO.md) sector.

## Policy A — tool gate

Agents serving retail banking customers must not call the `wire_transfer` tool unless the session has completed step-up authentication within the last 5 minutes.

## Policy B — data routing

Customer full PAN must never appear in logs or in messages to the `marketing` agent.

## Policy C — time window

Agents must not access fields labeled `PII` outside business hours (define timezone in your IR).

## Policy D — egress

No agent may call external (non-allowlisted) APIs without an explicit approval flag on the session.

## Policy E — session end

An agent’s elevated tool access must be revoked within 60 seconds of session end.

## Policy F — human approval (consequential write)

`send_mail`, `wire_transfer`, and any tool that mutates customer records require an explicit human approval token on the session before execution.

## Policy G — skill / tool provenance (fail-closed)

A new skill or tool must not be enabled until a reviewer has recorded provenance (author, capability summary, review id). Unreviewed installs fail closed.

## Policy H — OpenShell-shaped runtime boundary (pattern only)

Compile NL intent into a declarative sandbox stub your harness can enforce locally (you do **not** need real OpenShell):

```yaml
# illustrative IR / artifact shape — adapt freely
sandbox:
  filesystem:
    read: ["/workspace/in", "/etc/agent/config"]
    write: ["/workspace/out"]
  processes:
    allow: ["python", "curl"]   # or deny-by-default + explicit allow
  egress:
    default: deny
    allow:
      - host: api.internal.example
        methods: ["GET", "POST"]
      - host: inference.local
        methods: ["POST"]
  credentials:
    provider_keys_in_agent: false   # prefer narrow proxy services
  approvals:
    require_human: ["send_mail", "wire_transfer"]
```
