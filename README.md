# Derelict DJ

Derelict DJ watches a selected area of the screen while you play Derelict in Roblox. It chooses music from Netherwalker's [Odyssey of Respair](https://open.spotify.com/album/29yTMv0zLAOIJI2KfeyqzM) and shows the current scene and track in a terminal. All vision processing runs locally. The app never reads Roblox memory or sends input to the game.

## Start playing

Install 64-bit Python 3.10–3.13. Open **Start.command** on macOS or **Start.bat** on Windows. The launcher can create a project-local `.venv` and install the dependencies. The first run needs internet access for any missing packages. On macOS, allow screen recording for the program running Python. A black capture usually means the wrong display or missing permission.

1. Choose **5** to select your monitor. For a windowed game, use **6** to mark the play area. Keep notifications and private chat outside this area whenever possible.
2. Choose **1** for a normal YouTube tab. Open the dashboard in Chrome or Edge.
3. For automatic links, open `chrome://extensions` or `edge://extensions`. Enable **Developer mode**, click **Load unpacked**, and choose the `enlaces_escena` directory inside this project. If the extension is already installed from this directory, reload it after your session to pick up updates.
4. On the local dashboard, click **Derelict DJ · Scene Links** in the extensions menu. Keep the dashboard and the new music tab open while playing fullscreen. If the browser requests a user gesture, click **Play** on YouTube.
5. Return to Roblox. Press **Ctrl+C** in the terminal to stop. **Stop automatic changes** disconnects the tab without closing the detector.

Option **P** tests the links with simulated scenes. Option **3** is an offline demo with synthetic images and tones. Neither needs access to your desktop.

## Playback

| Menu | Source | Behavior |
| --- | --- | --- |
| 1 | YouTube, regular tab | The extension updates one tab without focusing it on each track change. YouTube controls playback, autoplay, volume and ads. A page navigation cannot crossfade. |
| 9 | YouTube, embedded | Keep the player visible. Fades depend on player readiness and browser rules. |
| 7 | Local music | Put your own recordings in `tracks/`. The Pygame mixer uses a 1.5-second crossfade and can play in the background. |

The selector ranks tracks by scene and chooses an unused title from the album. The next cycle starts after all 14 available selections. Local mode skips missing or unreadable files. A stable gameplay scene rotates near the track's expected end, with a default three-minute cap in Exploration. Map and Inventory hold their current selection until the scene changes. The regular YouTube tab has a seven-second minimum between confirmed scene changes. The dashboard reports link delivery, which cannot confirm audible playback.

The separate single *Crusades of the Elden Stav* is recognized for filename matching and excluded from automatic rotation. No audio files are distributed. Use option **4** to check local titles and see [tracks/README.txt](tracks/README.txt) for naming examples.

## Vision and learning

- The bundled starter model recognizes ten scene categories. The remaining choices in the capture menu need examples. The launcher copies `models/starter.pt` to `models/derelict_net.pt` when a local model is missing. A local model always takes precedence.
- The frozen MobileNetV3-Small backbone supplies deep features and texture features from seven earlier layers in one pass. Training fits a class-balanced linear classifier and a small set of representative feature vectors. The app uses MPS on supported Macs, CUDA on compatible Windows installations and CPU as a fallback.
- Grayscale menu geometry distinguishes the travel list, storage, shop and inventory. Menus take priority over the safe-zone icon. Combat and rest use contrast templates from the Spanish-language game HUD. HUD language, game versions, lighting and window scale can affect recognition. The health readout is informational.
- With auto-learning on, the app checks for the game HUD. It can save one sample every four seconds after a scene change or when uncertain. There is a 40-image cap per category, including manual examples. Two agreeing TinyCLIP views can suggest an environment. Unresolved samples go to `dataset/_dudas/` without a training label. They can inform rejection thresholds.
- A background worker processes a batch after 20 new samples, at normal shutdown or after 60 seconds without the game HUD. Check `models/last_training.txt` for the outcome. The app validates replacement weights and swaps the model between frames. Choose **A** to toggle automatic learning or pass `--no-learning` for one session.

### Review and measure accuracy

Review uncertain frames locally before assigning them to a category. Create a subfolder for each distinct burst under `dataset/<scene-id>/`. Preserve the original time grouping when moving frames and keep duplicates out. Use the existing IDs under `escenas` in `config.json` for folders. Options **2**, **F** and **G** collect manual bursts of 15. The optional global shortcuts use pynput and may need input permissions.

Run the following commands with the project Python environment active.

```sh
python app.py --capture --list
python app.py --capture --scene forest --global
python train_vision.py --device auto --batch-size 8
python validate_vision.py --device auto
python app.py --play --log
python -m unittest discover -s tests -q
```

Training reserves a whole burst per eligible scene for a quick check, then refits on all labeled examples. The separate validation command excludes automatic labels and repeatedly holds out a full burst, keeping each screenshot and its augmentation together. It trains temporary heads using only the remaining groups. It does not change the active model.

The starter model was fitted on 172 reviewed frames. In a local leave-one-burst-out check, 168 frames across eight categories could be assessed. Low health and Map each had only one burst. These are development results on one player's images, with repeated locations and adjacent minutes. They do not predict performance in a new session.

| Measure | Result |
| --- | --- |
| MobileNet with learned features alone | 104/168 · 61.9% |
| Top scene after menu and status cues, before smoothing | 152/168 · 90.5% |
| Correct among decisions above the acceptance threshold | 143/149 · 96.0% |
| Coverage | 149/168 · 88.7% |

An uncertain frame can hold the last stable scene briefly or fall back to Exploration. A confidence score is not a measured accuracy rate. Collect additional examples in different sessions to test generalization.

## Privacy and configuration

All captures stay on your machine. A screenshot may contain visible messages or notifications. The optional session report at `models/last_session.json` keeps up to 64 recent changes. The dashboard binds to loopback and exchanges scene, health, track and playback status information. The extension opens links in a dedicated tab and has no permission to read YouTube page content. Using YouTube connects the browser to YouTube.

Git excludes datasets, virtual environments, audio, backups, runtime reports and mutable model checkpoints. The starter contains learned weights and aggregate features without screenshots or sample paths. The small HUD templates contain only icon and text contrast. The TinyCLIP adaptation is described in [its source notes](models/TinyCLIP-SOURCE.txt). See the bundled [TinyCLIP](models/TinyCLIP-LICENSE.txt) and [TorchVision](models/TorchVision-LICENSE.txt) notices.

The interface, terminal, help and documentation are in English. Existing configuration keys, folder IDs, extension messages and legacy commands remain compatible with earlier versions. Run `python app.py --help` to see the English commands. Use `--image FILE` for a single offline prediction, `--diagnose` to check the monitor, and `--device cpu` to override automatic GPU selection.
