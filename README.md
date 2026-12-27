# vis-split: Visual Autosplitter

vis-split (the **splitter**) is a speedrun autosplitter for Linux. It watches a live capture of your game, recognizes a screen transition by its color, and tells LiveSplit to split. It runs natively on Linux/Wayland, outside Wine.

```
OBS Studio ──(H.264 over UDP or SRT)──> ffmpeg ──> raw frames ──> color detector + state machine
                                                                          │
                                                 LiveSplit Server <───────┘
                                                 127.0.0.1:16834     split (and, opt-in, start / unsplit)
```

For the full design, see `Project Overview.md`. For development rules, see `AGENTS.md`.

## Install

You need:

- Linux with `ffmpeg` on your `PATH` (`sudo pacman -S ffmpeg`)
- [uv](https://docs.astral.sh/uv/), with Python 3.12 or newer
- OBS Studio, for live capture
- Optional: `tesseract` and `tesseract-data-eng`, for [screen reading (OCR)](docs/OCR.md)

Clone the repository, and run every command from its folder.

```bash
uv sync                # core dependencies (OpenCV, NumPy, PyYAML)
uv sync --extra gui    # optional: adds the GUI (PySide6)
```

Check the install without OBS. The command plays a tiny test video through the whole pipeline:

```bash
uv run python -m autosplitter.main --config configs/test-white.yaml \
    --live tests/fixtures/testsrc_64x64.ts --width 64 --height 64
```

The install works if you see `Decoded: 64x64 BGR` and then `Source exhausted (EOF).` A match of 0% is expected.

## Connect OBS

The splitter reads its own low-cost video feed from OBS. Your stream is untouched. First create your **game config**, one YAML file per game:

```bash
cp configs/template.yaml configs/your-game.yaml
```

Then pick one of two feeds:

- **UDP** is the simpler setup, but it takes over OBS's Recording slot.
- **SRT** needs a plugin, and it leaves Recording free for a full-quality archive.

### Option A: UDP (OBS Recording slot)

1. Open **Settings → Output**, set **Output Mode** to `Advanced`, and open the **Recording** tab.
2. Set **Type** to `Custom Output (FFmpeg)`.
3. Tick **Show all codecs**. Without it, you may only see `mpeg2video`.
4. Fill in:

   | Field | Value |
   |---|---|
   | Container format | `mpegts` |
   | File path or URL | `udp://127.0.0.1:9733?pkt_size=1316` |
   | Video Encoder | `h264_nvenc` (GPU) or `libx264` (CPU) |
   | Video Encoder Settings | `bf=0` (nvenc) or `tune=zerolatency bf=0` (libx264) |
   | Rate Control / Bitrate | `CBR` / `4000 Kbps` |
   | Keyframe Interval | `1 s` |

   Don't add `delay=0 zerolatency=1` to nvenc. In testing, the two settings added 10 to 40 s of delay.
5. Under **Settings → Video**, set **Output (Scaled) Resolution** to `1920×1080`, even with a 2560×1440 canvas. Set **Common FPS Value** to your config's `capture.fps` (the included configs use 60).
6. Click **Apply**, then **Start Recording**.

The resolution must equal `capture.width` × `capture.height`. A mismatch garbles the frames without an error.

If you use 120 fps, double `detection.required_frames`, which counts frames. A good value is about `capture.fps / 20`.

### Option B: SRT (Branch Output plugin)

The [Branch Output](https://aur.archlinux.org/packages/obs-branch-output) plugin (OBS 30.1 or newer) runs a second encoder inside OBS.

If the AUR build fails with `-Wsfinae-incomplete`, add `-DCMAKE_COMPILE_WARNING_AS_ERROR=OFF` to the cmake call in the PKGBUILD.

1. Right-click your game **scene** → **Filters** → **+** → **Branch Output**.
2. In the filter's **Streaming** section, set **Stream Count** to 1 and the server to `srt://127.0.0.1:9733`. Leave the key empty. (The Recording section only writes files.)
3. Set the encoder to H.264, **1500 kbps**, keyframe interval 1 s, custom resolution `640×360`. Very low bitrates add delay (about 230 ms at 100 kbps).
4. In your game config, set:
   ```yaml
   capture:
     stream_url: "srt://127.0.0.1:9733?mode=listener&rcvlatency=20000"
     width: 640
     height: 360
     fps: 60
   ```
   The commands below then work unchanged.
5. Start the splitter **first**, then enable the filter (its eye icon or hotkey).

About the settings:

- `width` and `height` must equal the filter's output size.
- `rcvlatency` is the receive buffer in microseconds. Setting `20000` saves about 110 ms over the default.
- `capture.fps` must equal the filter's frame rate. To check it, stop the splitter, run the command below, then enable the filter:
  ```bash
  ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of default=nw=1 "srt://127.0.0.1:9733?mode=listener"
  ```

In testing, the delay from screen to splitter was about 250 ms.

## Set up your game

1. Save a frame of the transition from the feed, e.g., the flash after a level. The command saves frame 900 (15 s at 60 fps) to `snap.png`, so start it about 15 s before the transition:
   ```bash
   uv run python -m autosplitter.main --config configs/your-game.yaml --live --snap 900
   ```
   A short flash is easy to miss. If you miss it, try again, or record a run in OBS and save the frame from the video.
2. Set `roi`, the region of the screen the splitter watches. Its values are fractions of the screen (0.0 to 1.0), so they work at any resolution.
3. Measure the color in the region:
   ```bash
   uv run python -m autosplitter.main --config configs/your-game.yaml --probe snap.png
   ```
4. Copy the printed `your_color_name:` block (without the `colors:` line) into your `colors:` section. Rename it, e.g., `level_flash`. Raise `tolerance` if the color varies between runs.
5. Add one entry under `splits:` for each LiveSplit segment, in order. Set `color` to your color's name, and `threshold` to the fraction of `roi` which must match (start with 0.90).
6. Set `detection.reset_threshold` below `threshold` (e.g., 0.80).
7. Optional: to start your timer automatically, uncomment `start_transition:` and set `auto_start_timer: true`.
8. Check the config:
   ```bash
   uv run python -m autosplitter.main --config configs/your-game.yaml --check
   ```

To test recorded frames, pass them in order to `--detect frame1.png frame2.png ...`. The splitter feeds them through the same logic as a live run, so a split needs `required_frames` matching images in a row.

To copy segment names from a LiveSplit `.lss` file (or the same XML saved as `.xml`) into your config, run the following. The split counts must match.

```bash
uv run python scripts/sync_split_names.py configs/your-game.yaml run.lss --dry-run   # drop --dry-run to write
```

Included configs:

| Config | Contents |
|---|---|
| `configs/template.yaml` | Commented example for a new game |
| `configs/start-powerless.yaml` | 15 splits on a dark transition; start gate, timer following, OCR dry run, recording (read the note below) |
| `configs/mr_rich.yaml` | 12 splits; no start gate |
| `configs/test-white.yaml` | 4 splits and a start gate (starts your timer); for testing capture |
| `config.yaml` | 3-split example, used when you omit `--config` |

> **Before you use `configs/start-powerless.yaml`:**
>
> - With `--livesplit`, it starts your timer.
> - It reads the level number in [dry-run mode](docs/OCR.md) (needs `tesseract`), so it logs undos and sends none. If you change it to `ocr.mode: undo`, it can also undo **your finish**: if the level number stays on screen for about 4 s after you finish, the finish is undone and not restored.
> - Its `ocr.roi` fits a game inside a browser window.
> - It records every `--live` run to `~/Videos/Speedrun/`.

A **start gate** (`start_transition:`) is a color which marks the start of a run. The splitter waits for it before it watches the first split.

## Run

First, watch detection without LiveSplit:

```bash
uv run python -m autosplitter.main --config configs/your-game.yaml --live
```

The splitter prints a status line about 10 times a second:

```
#1420    59.8 fps  match  12.34%  NORMAL
```

`fps` should stay near `capture.fps`, and `match` should jump during a transition. Each split prints a `SPLIT fired` line. Press Ctrl-C to stop.

Then connect LiveSplit:

1. In LiveSplit, right-click → **Control** → **Start TCP Server**. You need to do it on every launch, unless you set **Startup Behavior** in the server settings.
2. Reset your timer. With `auto_start_timer: true`, the splitter starts it. Otherwise, start it yourself when your run starts.
3. Run:
   ```bash
   uv run python -m autosplitter.main --config configs/your-game.yaml --live --livesplit --loop
   ```

With `--loop`, the splitter gets ready for the next run after the start color (the start gate's, or else the first split's) has been off screen for `detection.restart_quiet_seconds` (3 s). **Reset your LiveSplit timer between runs yourself.** LiveSplit ignores splits while the timer isn't running.

Without `--loop`, the splitter exits after the last split. It may first wait for the LiveSplit timer to stop, or for `record.post_run_seconds`.

### What the splitter sends to LiveSplit

| Command | When |
|---|---|
| `split` | A transition is detected |
| `start` | The start gate fires, only with `auto_start_timer: true` |
| `unsplit` | Only with [`ocr.mode: undo`](docs/OCR.md), after a death looked like a finished level |
| `split` (again) | Only with `ocr.mode: undo`, if the undo turns out to be wrong |

The splitter never pauses, resumes, or resets your timer.

If LiveSplit is down, detection keeps running, but splits are lost (`split NOT DELIVERED`). The splitter reconnects when the server returns.

The status line shows the timer as `ls=Running:"Level 5"`. If LiveSplit's segment name doesn't contain the split name the splitter expects, you'll see `WARN: LiveSplit desync`. The warning can show once, harmlessly, while a transition is still on screen.

### Follow your manual changes

By default, the splitter doesn't notice what you do in LiveSplit. Turn following on under `livesplit:`. All keys are off by default.

| Key | Effect |
|---|---|
| `resync_on_unsplit: true` | If you press Unsplit, the splitter goes back to the same split |
| `follow_timer: true` | Also follows Skip Split, manual splits, timer reset, manual start, and run end |
| `follow_pause: true` | Also freezes detection while LiveSplit is paused (status `FROZEN`). Needs `follow_timer` |

The splitter checks LiveSplit every `poll_seconds` (default 2), so it reacts a few seconds late.

Limits of rollback and following:

- An Unsplit within 3 s of a split or a followed change is ignored.
- You can't undo the final split with Unsplit. Without `--loop` the splitter has exited, and with `--loop` it has usually rearmed already.
- With rollback alone, a reset and restart in the middle of a run looks like an undo. Skip Split isn't followed.
- With `follow_timer`, a reset or restart while LiveSplit is disconnected goes unnoticed.
- If LiveSplit's segment count differs from your config, the splitter stops following skips, manual starts, and run ends. Many LiveSplit servers can't report the count, so make sure the two counts match.
- If you reset while the start gate's color is on screen, `auto_start_timer` starts the timer again at once.

Limits of `follow_pause`:

- A transition just after you resume, before the next check, is missed. Split by hand, and the splitter follows. Keep `poll_seconds` small.
- A split detected just after you pause is ignored by LiveSplit. The splitter rolls back a few seconds later.
- Test your LiveSplit first: `uv run python scripts/livesplit_probe.py --active --test-pause`.

To test how your LiveSplit behaves before you rely on the splitter, follow [docs/LIVESPLIT_VALIDATION.md](docs/LIVESPLIT_VALIDATION.md).

## Optional features

### Undo a split after a death (OCR)

In some games, a death looks exactly like a finished level. The splitter can read the level number on screen and undo the split if the number didn't go up. See [docs/OCR.md](docs/OCR.md).

### Overlay

Add `--overlay` to `--live` to see the video with the watched region outlined. The window also shows the frame rate, match, current split, state, and LiveSplit status. Press **Esc** or **q** to stop the splitter.

### GUI

The GUI does everything without a terminal. It runs the same detection as `--live`, so LiveSplit following, undo, and looping work the same way.

```bash
uv run python -m autosplitter.main --gui
```

It opens the config you used last. To set up a new game:

1. Click **New** and name the game. The GUI copies the template.
2. Edit the **Config** tab, and click **Save**.
3. Click **Start**. The preview shows the feed with the watched region outlined.
4. During a transition, choose **Tools → Measure color in region**. Copy the printed color from the **Log** tab into your config.

| Control | What it does |
|---|---|
| Config picker, **New**, **Open** | Choose a game config |
| **LiveSplit**, **Loop** | Off until you click them |
| **Record** | On if the config has a `record:` section. Click to turn it off |
| **Start**, **Stop** | Run or end detection |
| **Split**, **Start Timer** | Send the command to LiveSplit by hand (needs **LiveSplit** on) |
| **Tools** | Check the config, measure a color, save a frame, test images, import split names from `.lss` or `.xml` |

Settings are locked while the splitter runs. Stopping can take a few seconds, and longer if a recording is being converted to `.mp4`.

To add the GUI to your app menu, with a taskbar icon, run `uv run python scripts/install_desktop.py` once.

### Standalone app

The standalone app carries its own Python and libraries, so it runs without uv. You still need `ffmpeg`, and `tesseract` for OCR.

```bash
scripts/build_standalone.sh                                    # builds dist/vis-split/ (about 450 MB)
uv run python scripts/install_desktop.py --standalone          # adds it to your app menu
```

Keep the whole `dist/vis-split/` folder together. The app stores your configs in `~/.config/vis-split/configs/`, starting with copies of the included ones. Rebuilding never overwrites them.

### Recording

The splitter can also save the feed it reads (`--record PATH`, or a `record:` section). Recording will be removed, so prefer OBS. Until then:

- A `record:` section records on every `--live`, without `--record`.
- The splitter creates the folder, and expands `~` in `path_template`.
- If the feed reconnects, the same file is **overwritten**.
- `scripts/record.sh` runs `start-powerless.yaml` with `--live --livesplit --loop` and recording, so it starts your timer.

## Troubleshooting

| Problem | Fix |
|---|---|
| `capture unavailable, reconnecting...` over UDP | Click **Start Recording** in OBS, and check the URL and port |
| The same message over SRT | Expected until you enable the filter |
| SRT connects after more than 10 s | Start the splitter before you enable the filter, or toggle the filter off and on |
| Frames look striped, or SRT fps reads in the hundreds | Make `--width`/`--height` (or `capture.width/height`) match OBS's output size |
| No frames, and `Error opening output` | Check that you can write to the `record:` folder |
| fps stays below `capture.fps` and delay grows | Your computer can't keep up. Lower the feed resolution and drop `--overlay` |
| Splits are seconds late, but fps is normal | The delay is in OBS. [Measure it](#measure-the-delay), and remove `delay=0 zerolatency=1` |
| `HINT:` about fps | Set `capture.fps` to the feed's real rate |
| `split NOT DELIVERED` or `DISCONNECTED` | Start the TCP server in LiveSplit, and check `livesplit.port` |
| Missed splits with no error | UDP can lose packets silently. Keep the bitrate steady (CBR) |

### Measure the delay

To test the splitter without OBS, stop OBS Recording and send a video with a clock to the same port:

Note the time, start the sender, and then start the splitter. Without an NVIDIA GPU, replace `h264_nvenc` with `libx264 -tune zerolatency`.

```bash
# Terminal 1: send a test video with a running clock
date +%s.%N
ffmpeg -re -f lavfi -i testsrc=size=1920x1080:rate=60:decimals=3 -pix_fmt yuv420p \
    -c:v h264_nvenc -b:v 4000k -bf 0 -g 60 -f mpegts "udp://127.0.0.1:9733?pkt_size=1316"
# Terminal 2: save frame 900 to snap.png
uv run python -m autosplitter.main --live --snap 900
```

The delay is `stat -c %.9Y snap.png` minus the noted time, minus the clock in `snap.png`. A healthy delay is well under 1 s.

To include OBS, show a clock in a window OBS captures:

```bash
uv run python -c 'exec("import cv2,time,numpy as np\nimg=np.zeros((300,1100,3),np.uint8)\nwhile True:\n img[:]=0\n cv2.putText(img,format(time.time(),\".3f\"),(20,200),cv2.FONT_HERSHEY_SIMPLEX,4,(255,255,255),8)\n cv2.imshow(\"clock\",img)\n if cv2.waitKey(1) in (27,113):\n  break")'
```

Run `--live ... --snap 300`. The delay is `stat -c %.3Y snap.png` minus the clock in the picture. The result is an upper limit, since the clock window adds some delay.

## Config reference

`--check` reports the exact error in an invalid config, e.g., `splits[2].threshold must be between 0.0 and 1.0`. Unknown keys are ignored without a warning, so check your spelling.

| Section | Keys (default in brackets) |
|---|---|
| `capture` (required) | `stream_url` (`udp://`, `tcp://`, `srt://`), `width`, `height`, `fps` |
| `roi` | `x, y, width, height` or `x1, y1, x2, y2` [middle half of the screen] |
| `detection` (required) | `required_frames` (matching frames in a row before a split), `reset_threshold` (match must fall below it before the next split), `restart_quiet_seconds` [3] |
| `colors` (required) | Named colors, each with `rgb` and `tolerance` |
| `splits` (required) | List of `id`, `name`, `color`, `threshold` |
| `livesplit` (required) | `host`, `port`, `timeout_seconds` [0.25], `reconnect_seconds` [5], `poll_seconds` [2], `resync_on_unsplit`, `follow_timer`, `follow_pause` [all false] |
| `start_transition` | `name`, `color`, `threshold`, `roi` [main `roi`], `auto_start_timer` [false] |
| `ocr` | See [docs/OCR.md](docs/OCR.md) |
| `record` | `path_template`, `convert_to` [off], `post_run_seconds` [3] |

While `--live` runs, the splitter rereads changes to colors, thresholds, `roi`, and `detection` (except `restart_quiet_seconds`). Restart it after other changes.

`path_template` accepts `{game}` (config file name), `{date}`, `{time}`, `{datetime}` (all UTC), and `{attempt}`.

## Command-line flags

| Flag | Effect |
|---|---|
| `--config PATH` | Game config [`config.yaml`; with `--gui`, the last one used] |
| `--check` | Validate the config and print a summary |
| `--probe IMAGE` | Print the average color in `roi` |
| `--detect IMAGE...` | Run images through detection, in order |
| `--live [SOURCE]` | Detect on the live feed, or on `SOURCE` (URL or video file) |
| `--gui` | Open the GUI |

The following flags work with `--live`:

| Flag | Effect |
|---|---|
| `--livesplit` | Send splits to LiveSplit |
| `--loop` | Wait for the next run after the last split |
| `--overlay` | Show the video and status |
| `--width N`, `--height N` | Override the frame size |
| `--snap N` | Save frame N to `snap.png`, then exit |
| `--max-frames N` | Stop after N frames |
| `--record PATH` | Save the feed (will be removed) |
| `--config-poll-interval S` | How often to reread the config [1] |

## Development

```bash
uv sync --extra gui                          # typechecking needs the GUI package
uv run pytest -v                             # tests (about 2 minutes, no OBS or LiveSplit needed)
uvx ruff check .                             # lint
uv run basedpyright src tests                # typecheck: 0 errors, no new warnings
uv run python -m autosplitter.main --check   # validate config.yaml
```

CI runs the tests, lint, and typecheck on pull requests and on pushes to `main`. See `AGENTS.md` for architecture rules.
