# Undo splits with screen reading (OCR)

In some games, a death looks exactly like a finished level, so the splitter splits on both. With OCR (optical character recognition), the splitter also reads the level number on screen. If the number doesn't go up after a split, the splitter can undo the split in LiveSplit.

Set up the splitter and LiveSplit first ([README](../README.md)). OCR works when the number on screen during your Nth split is N.

OCR is off unless your game config has an `ocr:` section. It has two modes:

- `verify_only` (default): reads the number and reports what it sees. It never changes anything. With an `undo:` section, it becomes a **dry run**, which logs what it would undo.
- `undo`: sends `unsplit` to LiveSplit. It needs `--live --livesplit`.

Always do the dry run first. A wrong undo changes your run.

## 1. Install Tesseract

```bash
sudo pacman -S tesseract tesseract-data-eng
```

## 2. Add the dry run to your config

```yaml
ocr:
  mode: verify_only
  roi: {x: 0.105, y: 0.0, width: 0.05, height: 0.055}   # where YOUR game shows the number
  engine:
    psm: 7                              # read a single line
    whitelist: "0123456789"
  patterns:
    "^\\s*(\\d+)\\s*$": null            # the whole text is the level number
  preprocess:
    threshold: color                    # keep only pixels in the text color
    text_color: [255, 255, 255]
    text_tolerance: 70
    blur: 0
    scale: 4
  undo:
    settle_seconds: 3.0
    min_confidence: 85.0
```

Pick the `roi` carefully. Save a frame with `--live --snap 300`, open `snap.png` in an image editor, and note the pixel box around the number. Divide `x` and `width` by the image width, and `y` and `height` by the image height. Take `text_color` from the editor's color picker.

- Cover all digits of your highest level, with about 2 px to spare on each side. A tight region once read `15` as `5`.
- Make sure the number is visible during play. The splitter only judges a split if it read the right level shortly before.

`threshold: color` ignores backgrounds and black bars. Set `text_tolerance` to about half the brightness difference between the text and its background.

Keep the pattern anchored (`^...$`). Without the anchors, a menu screen with any number can count as a level.

In `patterns`, a value of `null` means the digits in the first group, `(\d+)`, are the split number (1 is the first split). A pattern without a group never matches. A number as the value picks a fixed split, and 0 is the first split.

## 3. Run the dry run

```bash
uv run python -m autosplitter.main --config configs/your-game.yaml --check
uv run python -m autosplitter.main --config configs/your-game.yaml --live --loop
```

`--check` should show `ocr backend: tesseract_cli OK` and `ocr undo : DRY RUN`.

Play several runs with deaths. The status line shows what the splitter reads:

| Status | Meaning |
|---|---|
| `ocr=5=` | Read 5, which agrees with the splitter |
| `ocr=5!` | Read 5, which disagrees |
| `ocr=?` | No clear reading yet. If it stays, check `roi`, the color, and the pattern |
| `ocr=n/a` | Tesseract isn't available |
| `ocr=err` | Repeated reading errors |
| `undo?` | The splitter is judging the split which just fired |

After each split, you should see:

- `HUD advanced +X.XXs after split` after a finished level: the on-screen number (HUD) went up X seconds after the split
- `would UNDO split ...` after a death

`no baseline` means the splitter didn't read the level before the split.

## 4. Tune the timing

**If the number updates later than the splitter waits, a good split is undone.** Set `settle_seconds` to about 1.5 times the largest `HUD advanced +X.XXs` in your dry run.

The splitter waits `settle_seconds` (3) after the split, and at least `post_clear_seconds` (1) after the transition ends. Then it reads the same old number for `confirm_seconds` (1). An undo takes about 4 s. With `1.0`, `0.5`, and `0.6`, it takes about 1.7 s, but a late number is more likely to cause a wrong undo.

## 5. Turn on undo

First, check how your LiveSplit handles the commands with [LIVESPLIT_VALIDATION.md](LIVESPLIT_VALIDATION.md). Then change two lines in your existing sections. Don't paste a second `livesplit:` or `ocr:` section, because it replaces the first.

```yaml
livesplit:
  follow_timer: true    # required: repairs any mismatch with LiveSplit (keep your other keys)
ocr:
  mode: undo            # keep your other keys
```

```bash
uv run python -m autosplitter.main --config configs/your-game.yaml --live --livesplit --loop
```

`--check` should now show `ocr undo : ACTIVE (will send unsplit)`. Test on a throwaway splits file.

After a death, the splitter:

1. Sends `unsplit`.
2. Reads LiveSplit's split number to confirm it.
3. Goes back one split.

You'll see `LiveSplit: UNSPLIT sent -> index N (verified)`. The splitter skips the undo, and logs why, if LiveSplit is disconnected, paused, or on another split. If it can't confirm the result, it retries for up to 5 s and then prints `could not confirm unsplit`. The video stalls briefly during an undo, up to about 2 s with a LiveSplit which doesn't answer.

### If the undo was wrong

With `recover_late_hud: true` (default), the splitter keeps watching for `recover_seconds` (default 10). If the next level number appears after all, and no other split has fired, the splitter splits again. The new split time is late by the delay of the number, and the original time is lost.

## Undo the last level (optional)

Set `apply_to_last_split: true` under `undo:` only if your game's level number **disappears** after you finish, and **stays** after you die on the last level.

The splitter waits `settle_seconds` + `last_split_extra_settle_seconds` + `confirm_seconds` (about 6 s with the defaults). If the number is gone, the run is finished. If it is still there, the splitter undoes the split.

- **A wrong undo of a real finish is not recovered.** If the number stays on screen longer than the wait after you finish, the splitter undoes your finish.
- The splitter doesn't exit, or rearm with `--loop`, while it is still deciding (at most `window_seconds`).
- A stalled computer can stretch a short-lived number past the wait, and cause a wrong undo.

## Limits

- Only one split can be undone at a time. Two deaths within a few seconds leave the splitter and LiveSplit out of step.
- While they are out of step, every later split logs `no baseline`, and no undo happens. Fix the split in LiveSplit, or reset.
- If the number appears after `recover_seconds`, or recovery is off, the splitter stays one split behind the game. Fix it by hand.
- A consistent misreading (an 8 read as 9) can cause a wrong re-split. Set `recover_late_hud: false` if your digits are unreliable.
- The GUI undoes the same way, when `mode` is `undo` and **LiveSplit** is on.
- No undo has been tested on real game footage, only with synthetic video and a fake LiveSplit. For `start-powerless.yaml`, reading the number and its delay were measured on real recordings without deaths. The LiveSplit commands were checked against a real LiveSplit (2026-10-30).

## Keys

Restart the splitter after changing any `ocr` key. Misspelled keys are ignored without a warning.

| Key under `ocr` | Default | Meaning and allowed values |
|---|---|---|
| `roi` | middle half of screen | Region with the number; same forms as the main `roi` |
| `enabled` | `true` | Turns OCR on or off |
| `mode` | `verify_only` | `verify_only` or `undo` |
| `patterns` | none | Regular expression → `null` or split number. Required with `mode: undo` or an `undo:` section |
| `poll_interval_frames` | 3 | Frames between readings |
| `max_reads_per_second` | 4 | Above 0, up to 30. Higher is faster and uses more CPU (about half a core at 4) |
| `engine.psm` | 7 | Tesseract page mode, 0–13 |
| `engine.min_confidence` | 60 | 0–100 |
| `engine.whitelist` | none | Characters Tesseract may read |
| `engine.language` | `eng` | |
| `engine.backend` | `auto` | `auto` or `tesseract_cli` (`tesserocr` is not implemented) |
| `engine.timeout_seconds` | 2 | |
| `preprocess.threshold` | `otsu` | `otsu` (automatic), `none`, or `color` |
| `preprocess.text_color` | none | RGB; required with `color` |
| `preprocess.text_tolerance` | 40 | 0–255 |
| `preprocess.scale` | 4 | Upscaling, 1–8 |
| `preprocess.blur` | 3 | 0 or an odd number |
| `preprocess.pad` | 10 | Border in px, 0–50 |
| `filter.consensus_frames` | 3 | Matching readings needed |
| `filter.jump_consensus_frames` | 6 | Readings needed for an unexpected number |
| `filter.max_age_seconds` | 0.5 | Older readings are dropped |
| `filter.min_confidence` | engine's | 0–100 |
| `undo.settle_seconds` | 3 | Wait after the split |
| `undo.post_clear_seconds` | 1 | Wait after the transition ends |
| `undo.confirm_reads` | 3 | Readings needed to undo |
| `undo.confirm_seconds` | 1 | Time the readings must cover |
| `undo.window_seconds` | 10 | Give up after; must exceed the waits above |
| `undo.min_confidence` | 80 | 0–100. The highest of the three `min_confidence` values applies |
| `undo.require_baseline` | `true` | Require a correct reading before the split |
| `undo.baseline_seconds` | 2 | How recent the correct reading must be |
| `undo.apply_to_last_split` | `false` | Also judge the last split |
| `undo.last_split_extra_settle_seconds` | 2 | Extra wait for the last split |
| `undo.recover_late_hud` | `true` | Split again if the number was only late |
| `undo.recover_seconds` | 10 | How long to watch after an undo |

`confirm_reads: 1` with `confirm_seconds: 0` is rejected.

## Video quality

The reader needs a sharp picture:

- Use **640×360 or larger**. At 320×180, nothing reads.
- Use NVENC at **200 kbps** or more, or x264 at **400 kbps** or more.
- Don't blur the feed. Downscale with Lanczos or Bicubic.

A bad picture can produce a wrong digit with high confidence, and repeated readings don't catch it. Keep `undo.min_confidence` at 85 or higher. For white text on gray, `text_tolerance: 70`, `blur: 0`, and `scale: 4` read best.

### Measurements

The numbers come from one game frame (`tests/fixtures/example_hud.png`, digit `8`), one font, and synthetic motion, so your results may differ. A reading is good if it says `8`. The tests used tesseract 5.5.4, 30 fps clips, and 20 sampled frames.

| Encoder at 640×360 | Good readings |
|---|---|
| NVENC, 100 kbps or more | 20/20 |
| NVENC, 50 kbps requested (about 118 actual) | 17/20 |
| x264, 400 kbps or more | 20/20 |
| x264, 200 kbps | 18/20 |
| x264, 100 kbps | 10/20 |
| x264, 50 kbps requested (about 90 actual) | 0/20 |

Image damage on single frames:

- JPEG quality 10 still reads at 640×360. At 480×270, quality 20 and lower fails.
- A 5×5 blur breaks reading at 640×360, and a 3×3 blur breaks it at 480×270.

On the 14 hardest cases (62 frames), `text_tolerance: 70` with `blur: 0` and `scale: 4` got 36 correct readings with confidence 80 or more. The defaults got 17 to 18. With the tuned settings, 3 wrong digits still reached confidence 80.
