# Account, modes and billing

## Get an API key

Registration needs no approval: the workspace is active as soon as the email is verified.

1. Sign up at [console.marscompute.ai/register](https://console.marscompute.ai/register) with an
   email code or Google.

   ![Sign up](images/signup.jpg)

2. Save the billing profile at [Billing, Profile](https://console.marscompute.ai/tenant/billing/profile):
   legal name, country and address, and accept the Terms.
3. Add credit at [Billing, Credits](https://console.marscompute.ai/tenant/billing/credits), by card.
   A job starts only while the balance reaches its minimum ($100 for a fast job; `marstrace credit`
   shows it). The minimum is held while the job runs, not charged.

   ![Add credit](images/add-credit.jpg)

4. Open [API keys](https://console.marscompute.ai/tenant/api-keys), choose **MarsTrace** under
   **Models** and create a key. It starts with `mt_live_` and is shown only once. A workspace admin
   can give it a lifetime spending limit in the same form.

   ![Create a key](images/create-key.jpg)

5. Set it where the agent starts: `export MARSTRACE_API_KEY=mt_live_...`.

Before you have a key, `marstrace hardware` lists the GPUs, `marstrace check <job dir>` checks a
job offline, and the agent-token rates are on [marscompute.ai/marstrace](https://marscompute.ai/marstrace).

## Modes

| Mode | What you get | Time |
|---|---|---|
| **Profile only** (`fast`) | A timeline inside your kernel (per loop, phase and warp role), with an analysis of where the time goes | minutes |
| **Thinking, light** (`thinking-light`) | The profile, then an agent optimizes your kernel and returns a patch and a report | about 1 hour |
| **Thinking, heavy** (`thinking-heavy`) | The same, with a larger budget for deeper changes | up to 5 hours |

The thinking modes are offered when MarsCompute enables them; `marstrace hardware --json` lists the
modes on offer, and `marstrace estimate` refuses one that is not. They need your source code, plus commands to build,
run and check it. The agent keeps a change only if it is measurably faster and still passes
your check. [examples/matmul-optimize](../examples/matmul-optimize) is a working layout.

GPUs: H200, B200 and B300, with CUDA 13.0.

## Billing

You pay for the agent's tokens; GPU time is free. Before you submit, `marstrace estimate`
shows the typical cost and a hard cap. A job that delivers nothing usable is free.

## Your data

Your code runs on a fresh GPU machine with no network, which is deleted afterwards. Your
uploads are deleted 24 hours after the job ends, and results 30 days after.
