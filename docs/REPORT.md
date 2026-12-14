# Savings report page

`scripts/savings_report.py` writes one tenant's savings report as a single self-contained HTML file. It builds the same two reports the proxy serves (`GET /v1/savings` from `Ledger.report`, `GET /v1/shadow` from `ShadowStore.report`) and hands them to `tine.report_page.render`. The page adds almost no arithmetic: every cost, saving and share is one the reports computed.

## Getting the ledger out of a running container

The ledger is a SQLite file in WAL mode. While the proxy runs, the newest rows are in `ledger.sqlite3-wal`, beside the main file. A copy of `/data/ledger.sqlite3` alone can lack rows. On the first real container run (an image of the earlier Dockerfile, [DEPLOY.md](DEPLOY.md)) it had no tables at all.

Make the copy with the package's own command, then copy that one file out:

```bash
docker compose exec tine python -m tine backup-ledger --output /data/ledger-copy.sqlite3
docker compose cp tine:/data/ledger-copy.sqlite3 ./ledger-copy.sqlite3
docker compose exec tine rm /data/ledger-copy.sqlite3
```

Then make the page on the host, from the copy and the policies file the container reads
(`deploy/config/route-policies.json` or `deploy/config/shadow-policies.json`), naming the tenant whose
policy to take from it:

```bash
python scripts/savings_report.py --ledger ./ledger-copy.sqlite3 --tenant TENANT \
  --policy deploy/config/route-policies.json --output report.html
```

- The command reads the ledger at `TINE_LEDGER_PATH`, or the file given with `--ledger`. With neither it looks where the proxy would, `artifacts/ledger.sqlite3`.
- It uses SQLite's online backup API through a read-only connection, so the proxy keeps running and writing. The copy is one snapshot: every committed row and no half-written one.
- The copy is a single file with mode 600 and no `-wal` or `-shm` file beside it. `scripts/savings_report.py --ledger` reads it as it is. It prints the row counts of the copy.
- It refuses to replace an existing file unless `--force` is given, and never writes over the ledger itself. The ledger file is not changed. Run on a ledger that no process has open, it leaves an empty `-wal` file and a `-shm` file beside it.
- Even with `--force`, a destination with `-wal`, `-shm` or `-journal` files beside it is refused. Choose a new backup filename; do not delete another database's support files to bypass the check. The source ledger's support files are also invalid destinations. These path checks do not lock the destination against another process opening it, so do not force-replace a database in use.
- It writes only in the output's directory: a temporary file there, renamed when complete. Under the container's read-only root that leaves `/data` and `/tmp`. Use `/data`: `/tmp` is a tmpfs, and `docker cp` cannot read a file from a tmpfs.
- The copy stays on the volume until you remove it (the third line above) or replace it with `--force`, and the volume needs room for it. It holds prompts and responses: protect it like the ledger, on the host too.
- Given the main file copied alone, `scripts/savings_report.py` stops with "it has no requests table" and names this command.

Status: on 2026-11-17 the command was run in the image built from the earlier Dockerfile, with this code mounted over the image's copy, under the compose file's restrictions (read-only root, `/tmp` as tmpfs, uid 10001, no capabilities) and with no network. A stand-in process kept the ledger open and wrote to it; the proxy itself was not running. `docker exec` and `docker cp` were used: the `docker compose` forms above were not run then. The container self-test later ran `backup-ledger` and `docker compose cp` once in the image of the current files, against a stand-in provider (2026-11-17, `results/2026-11-17-container-selftest`). The backup to `/data` copied out complete, the plain copy of the main file had no tables, and `docker cp` from `/tmp` failed as said above. It was also run outside Docker on a copy of the first container run's ledger (40 requests). No customer has used it.

## Usage

```bash
python scripts/savings_report.py --ledger LEDGER --tenant TENANT --policy POLICY.json --output report.html
python scripts/savings_report.py --report-json saved.json --tenant TENANT --note "Where the figures came from" --output report.html
```

| option | meaning |
| --- | --- |
| `--ledger` | ledger SQLite file; opened read-only |
| `--report-json` | JSON with a `shadow_report` and/or `ledger_report` object, in place of a ledger |
| `--tenant` | tenant the page is for; a saved report or policy for another tenant is refused |
| `--policy` | policy JSON to describe on the page: one frozen policy as `tine freeze-policy` writes it, or the file the proxy reads (`TINE_ROUTE_POLICIES` or `TINE_SHADOW_POLICIES`: tenant, then provider, then policy), from which the `--tenant` policy is taken |
| `--provider` | with the proxy's policies file: which of the tenant's policies to describe (`anthropic` or `openai`), when it has one for more than one provider |
| `--generated-at` | time to print on the page; default is now, in UTC |
| `--note` | one line shown under the headline, for example where the figures came from |
| `--output` | HTML file to write, separate from all inputs and the ledger's SQLite support files |

- `--ledger` opens the SQLite file read-only and never runs the `Ledger` or `ShadowStore` constructors, which would change the file. A ledger with no shadow table gives no shadow section. For a ledger in a running container, make the copy as described above.
- `--report-json` reads saved reports, such as the output of `scripts/shadow_replay.py` or saved `GET /v1/savings` and `GET /v1/shadow` responses. No model is called and nothing is sent anywhere.
- The output must not alias the ledger, saved report JSON or policy, or the ledger's `-wal`, `-shm` or `-journal` paths. Direct paths, symbolic links and existing hard links are checked before loading the reports. If the command rejects an output collision, select a distinct HTML filename; opening the ledger read-only does not make it a valid output destination. An existing, separate HTML report can still be overwritten.
- `--policy` takes either one frozen policy (the output of `tine freeze-policy`) or the proxy's own policies file, which maps tenant to provider to policy ([PROXY.md](PROXY.md)). From the proxy's file the script describes `--tenant`'s policy. If that tenant has a policy for more than one provider, name one with `--provider`; without it the script stops and lists the providers. A tenant or provider the file does not hold is refused with the tenants or providers it does hold. `--provider` with a single policy file is refused. The ledger and shadow figures are the tenant's on every provider, whichever policy is described.
- With `--ledger` and `--policy`, the script compares the policy with the digests stored on each shadow row. A row belongs to the policy when it was run with that file, or with a file of the same frontier, stages, answer pattern and `answer_compare`, such as the policy frozen again. If any shadowed request ran with a different policy, it adds a note to the page and prints a warning. The note also says that the drift check counts only requests run with this policy.
- With `--policy`, it warns on stderr when the policy file was edited after freezing, and refuses a policy with malformed guarantee numbers ([POLICY.md](POLICY.md)). A policy for another tenant is refused with "The policy file names tenant ...".
- With `--ledger` and `--policy`, the shadow report runs the drift check for that policy ([PROXY.md](PROXY.md), The drift check). It counts accepted answers that differ from the frontier's, as a share of the shadowed requests the policy was run on and as a share of the accepted answers. It compares each share with what the policy's certification allows for: its epsilon plus its drift baseline, or plus a default when the file records none (10 points of requests, a third of accepted answers). It does not measure the loss. Without `--policy` there is no drift check. With `--report-json` the page shows the check the saved report holds, in that report's own words.

## What is on the page

1. **Headline.** One title line, then any sentences that qualify it. When the ledger report's `holdout_estimate` has a figure, it leads as the measured saving under routing: "Measured under routing, from a random frontier holdout: routed requests cost X% less per request than requests held out for the frontier model (95% interval for the saving: L% to H%), on N routed requests and M held out. It is an estimate from a random sample, and it does not measure quality." A negative figure is worded as routed requests costing more, "so there is no saving". When `saving_is_upper_limit` is true (some routed requests have a cost that is not fully known and are counted at their known part), the sentence says "at most X% less" and "95% interval for that upper limit", gives the routed count with how many of them were counted at their known part, and a negative figure reads "at least X% more". The sentences below it then say that the per-request measured figure covers escalated and held-out requests only. Otherwise a measured saving leads, then a shadow projection, then a saving on estimated baselines. When the measured saving leaves out confirmed successes, the title says how many it covers and gives no dollar figure; the sentences below give the measured amount and say that under live routing the frontier's cost is measured only for requests that escalated to it, so the figure is not the policy's saving. They then point to the estimated figure ("Estimated, not measured") and the shadow projection ("Projected, not measured"), or say neither exists. With nothing to stand on, the headline says so instead of showing a zero.
   - When the shadow report carries `drift_warning`, the first headline sentence is that warning, in a boxed paragraph above the title line ("Warning. Cannot confirm the certification on this traffic: ..."). A `drift_notice` is not a headline: it is shown once, with the shadow figures.
   - When shadow coverage is below 100%, or any sampled request streamed, a sentence follows the projection: "Shadow mode ran on X of Y sampled requests (Z%); the rest were skipped (...), so busy periods count for less than they should." and how many sampled requests were streamed. Coverage is rounded down. Under live routing it follows the "Projected, not measured" sentence.
2. **Note**, from `--note` and any policy-mismatch note.
3. **Shadow mode.** Requests shadowed; answered by cheaper models; same answer as the frontier, or "not compared" for code checks; requests with all costs known and those left out; frontier cost, projected policy cost and projected saving; after it, "Sampled requests shadow mode could have run" (with the share shadowed), "Skipped because shadow runs were busy", "Skipped because shadowing had stopped", "Shadow runs that failed before they were recorded" and "Sampled requests that were streamed, never shadowed"; when the report counts them, "Skipped while shadow mode was paused for the provider's rate limit", "Skipped over the shadow call cap per minute" and "Shadow runs left out because the provider refused a call (429 or 529)"; with a report from `GET /v1/shadow`, "Paused for a provider's rate limit when the report was read" (each provider, until when and why; a report read from the ledger has no pause state, which the proxy keeps in memory); what shadow mode itself cost, shown as "at least" when some calls or checks have unknown cost, with that count on its own row; shadow calls made and failed; "Sent to the frontier model untried, because the request defined tools" when that count is above zero; "Accepted answers that differ from the frontier model's" (count, and the share rounded up; over every shadowed request, like the row for the same answer), "Differing share the certification allows for" when the report states it (for example "5.89% of requests: the quality limit of 4.00% plus 1.89% for answers that differed without a loss on 692 graded tasks; 6.66% of accepted answers", or "... plus a default 10.00% (the policy file records no baseline); 33.33% of accepted answers"), "Drift check is for the policy on" when the tenant has several shadow policies, "Requests run with another policy, left out of the drift check" and "Requests the drift check counted" when there are such requests, and "Drift check" (the report's `drift_check`, word for word), with the drift warning repeated, or the drift notice ("Accepted answers differ from the frontier's more often than on the graded tasks: ...") when there is one; sampling state when the saved report has it.
4. **Ledger**, in four tables, five with a holdout: requests (recorded, confirmed, failed, pending, cost not known, cache hits); "Measured under routing: random frontier holdout", when the report has a `holdout_estimate` (requests in each group with known costs; routed requests counted at the known part of their cost, or in a report from before that change those left out; held-out requests left out; the mean cost per routed and per held-out request, the saving and its 95% interval, the method in words; with routed costs not fully known the routed mean reads "at least", the saving "at most" and the interval "an upper limit"; until each group has 30 requests the saving reads "not shown until each group has 30 requests with known costs"); measured against the frontier model (answer cost, routing cost, the frontier's measured cost, the measured net saving); estimated, not measured (successes whose frontier cost was estimated, the estimated saving on them, and successes in none of these figures); spend (known answer, routing and total spend, and known spend per confirmed success). The measured saving uses only baselines the proxy measured: baselines a caller supplied through the outcome endpoint are left out of it. When any confirmed success has one, the third table is titled "Estimated or caller-supplied, not measured" and adds how many and the saving on them, marked "the caller's figure, not measured", and the headline adds a "Supplied by the caller, not measured" sentence after the estimated one.
5. **The policy in plain words**, when `--policy` is given: each stage as a sentence, the frontier fallback, the quality limit and confidence, whether it is certified, the loss bound and the graded tasks it rests on, and the offline estimate made when it was frozen. The guarantee table starts with a "Policy file" row giving the freeze digest state, and names the "Tenant named in the policy file". When the file was edited after freezing, "Certified at this limit" reads "not confirmed: the file was edited after freezing" and a warning paragraph is shown. For a policy with agreement stages it says which pattern reads answers, or that the file names none. For a policy with stages a last sentence gives its drift baseline ("When the policy was frozen, 7 of its 692 certify and test tasks had an accepted answer that differed from the frontier model's without being a loss; the drift check allows for up to 1.89% on top of the quality limit."), or says that the file records none, so the drift check uses a default allowance of 10 points and shows only large changes. A policy whose stages are all named checks gets "This policy's answers are accepted by a named check and are never compared with the frontier model's, so it has no drift check." Beside a report saved before the check used a baseline the sentence is left out: that report was made with another check.
6. **What this does and does not show**: the limits in plain words, including "The policy file is not signed.", and every scope text the reports carry, word for word.

## Rules the page keeps

- A missing or null value, or a value of the wrong type, is shown as "not known", never as 0.
- Every value from data is HTML-escaped, including tenant, time, note, model and check names, scope texts and sampling state.
- The page loads nothing: no script, font, image or link. Styling is one `<style>` block with light and dark colours, and the page still reads correctly where a mail client drops styles.
- No percentage is rounded in the policy's favour. Savings and shares are rounded down (53.46% shows as 53.4%); the loss bound and observed loss are rounded up. Dollar amounts are rounded to the nearest shown digit, with three significant digits below $1. The share of differing answers the drift check allows for, and its parts, are levels and not results: they are rounded to the nearest shown digit, as the drift check's own sentence shows them.
- A saving against an estimated baseline is never added to the measured saving and is always labelled "estimated, not measured". A shadow figure is always labelled a projection. The holdout saving has its own table and sentence; no estimated or projected figure is added to it.
- The holdout saving and both ends of its interval are rounded down.
- A loss is called a loss.

## Limits

- Built and tested with stand-in data and a replay of benchmark answers only. It has never been made from real traffic or seen by a customer. On 2026-11-16 a team member opened the two example pages (`artifacts/demo/savings-report-replay.html`, `savings-report-live.html`) in a desktop browser and confirmed they render correctly. Contrast was checked by computing it (every text colour passes WCAG AA in both themes); layout at phone width and in mail clients has not been checked.
- Outcomes and baseline costs come from the caller; the page does not verify them.
- The ledger report does not say which requests escalated. The page infers the escalation story from counts: when estimated baselines exist, routing is certain; otherwise the explanation is worded "if the proxy routes through a policy".
- An estimated baseline is the returned answer's token counts at the frontier's prices; a frontier answer could have been longer or shorter. The ledger report gives no estimated baseline total, so the estimated saving has no percentage.
- Shadow spend sums only known costs and is a lower limit while any call or check has unknown cost.
- A streamed request's answer cost counts in known spend when its stream carried usage ([PROXY.md](PROXY.md)). Its frontier cost is never measured, so it is never in the measured saving.
- Shadow comparisons are equality of answers, not correctness.
- The holdout saving is an estimate from a random sample with an approximate interval. It assumes the routed and held-out requests are alike, which the random choice provides, and it pools every policy and audit rate in the ledger. It does not measure quality. While some routed requests have a cost that is not fully known, it is an upper limit on the saving, and the page says so. It has been shown only with stand-in data, never with real traffic.
- The reports do not name the policy behind each figure; the digest check that catches a mismatch runs only with `--ledger`.
- The page does not show `caller_baseline_*` from `GET /v1/savings`, or `check_rejection_reasons` and `check_step_rejections` from `GET /v1/shadow`, yet.
- Saved report JSON from before the coverage and drift fields (for example the checked-in `results/2026-11-16-shadow-replay` JSON) has none of them, so neither the coverage rows nor the drift warning appear on a page made from it. That JSON also predates the change that counts calls with no extracted answer as failed: a re-run with current code reports 317 failed shadow calls where it shows 0, at 100% coverage. Its drift check reads "rough check, no warning": 58 of 1,099 accepted answers differ from the frontier's, 4.10% of the 1,414 shadowed requests and 5.28% of the accepted answers, and the shipped policy file records no drift baseline, so the allowance is its 2% limit plus the default 10 points of requests, and a third of accepted answers. The check that compared that share with the 2% limit alone warned there, although the graded loss was 0.99%. The example pages in `artifacts/demo/` are local files that git ignores, so they are not regenerated by any commit; regenerate them with the commands above and `artifacts/demo/make_live_example.py` before showing them.
- Figures rounded to the nearest tenth elsewhere (for example 53.5% in `results/2026-11-16-shadow-replay/README.md`) show one step lower here by design.

## Tests

```bash
pytest tests/test_report_page.py
pytest tests/test_ledger.py -k backup
```
