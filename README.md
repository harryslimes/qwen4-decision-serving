# qwen4-decision-serving

Serve colesmcintosh/Qwen4-35B-A3B-Decision (a decision-model adapter for Qwen4-35B-A3B) on the GX10 for orca-voice-nav.

Two services, see `scripts/start.sh`:

- **Infernix** on `100.73.210.77:8096` (OpenAI-compatible, plus its native `POST /v1/decide`).
- **`scripts/decide_shim.py`** on `100.73.210.77:8094`: the public endpoint. It answers `/v1/decide`, and proxies everything else to Infernix.

## `POST /v1/decide`

Request: `{ model, state, questions: { <name>: { type: 'choice' | 'noul' | 'score', instructions, criteria } } }`.
Response: `{ answers: { <name>: { type, choice, probabilities?, confidence?, ... } } }`. The `model` field is a label; the server serves one model.

### Option labels (choice questions)

Choice questions are answered with the adapter's trained prompt (transformers' `DECISION_PROMPT`, one user turn, thinking off). Each option is rendered as a line `A. <key>: <description>` and the model is asked for the label of the best option. Labels are the adapter's trained ones, in order:

- slots 1–26: `A` to `Z`;
- slots 27–52: `a` to `z`.

Every label is a single token in the Qwen4 tokenizer (checked against `tokenizer.json`), and the shim reads the one token the model generates. The labels are read exactly as they are trained, so a lowercase slot is not read as its uppercase twin.

The shim sends the options with the client's own keys. `choice` is the key exactly as sent (`o0`, `k0`, `A`, `a`, …); the keys are never relabelled or renumbered.

Probabilities: Infernix does not return log probabilities, so a choice answer carries `choice` and `label` only, with no `probabilities` or `confidence`. Use `?prompt=infernix` to get Infernix's own labelling with probabilities (calibrated at T=1.15); that path has the lowercase-slot problem above, so it is for comparison only.

Noul and score questions go to Infernix's `/v1/decide` unchanged, with the adapter's calibration temperature applied to their probabilities.

### Option limit

**At most 52 options per choice question.** Above that the server answers HTTP 400 and never truncates or relabels:

```json
{"error": {"code": "too_many_options", "max": 52, "question": "<name>", "message": "..."}}
```

`GET /v1/models` states the limit: each model has `max_options: 52`, and the top-level `decide` object describes the labels and the error.

## Testing

```sh
# option-slot probe: 26, 52 and 53 options, the target in each slot in turn; prints a table and p50 latency
python scripts/probe_label_case.py --url http://100.73.210.77:8094/v1 --model Qwen4-35B-A3B-Decision --options 26 52 53
```

Expected: 26/26 in slots 1–26 and 26/26 in slots 27–52 at N = 52. At N = 53 the probe reports the 400.

## Deploy

The shim is started by `scripts/start.sh` from this checkout. After changing `scripts/decide_shim.py`, restart only the shim unit (Infernix is untouched):

```sh
systemctl --user restart qwen4-decision-shim-8094.service
curl -s http://100.73.210.77:8094/v1/models
```

To test a copy on a spare port first: `python3 -I scripts/decide_shim.py --upstream http://100.73.210.77:8096 --host 127.0.0.1 --port 8097`.
