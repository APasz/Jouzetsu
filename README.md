# Jouzetsu

Self-hosted web interface for [LM Studio](https://lmstudio.ai/), built with
FastHTML. It streams chats with local models and stores conversations and
character profiles as JSON files you control.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- An optional local LM Studio, Ollama, Strata, or OpenAI-compatible Chat Completions server
  (the application also works while inference is unavailable)
- Linux only

## Run

```sh
uv sync
uv run jouzetsu
```

Open <http://127.0.0.1:8080/>. Jouzetsu listens on port 8080 by default, so a
LAN device can use `http://<host-lan-ip>:8080/` after approval.

On first run, it writes `config.json` and `data/` in the source checkout. For
an installed or portable copy, choose an explicit application home:

```sh
jouzetsu --home /path/to/Jouzetsu
# or: JOUZETSU_HOME=/path/to/Jouzetsu jouzetsu
```

## Included

- Streaming chats with per-chat model, sampling, prompt, reasoning, and
  British-spelling settings; messages can be edited, regenerated, continued,
  forked, merged, truncated, or deleted.
- Multiple independently configured backends, FIFO queues, concurrency limits,
  manual model registration and aliases. Native backends also support model loading
  and optional application-managed idle unloading.
- Vision chats with multiple JPEG, PNG, or WebP images: upload, paste, or drop
  images into the composer, preview them, and send them with or without text.
- Optional local image generation through ComfyUI. Choose a workflow and
  enter an image prompt from the composer's **+** menu.
- Character profiles and JSON preset packs; start immutable single-character or
  multi-character chats in Roleplay, Assistant, Story, or Custom prompt modes.
- Shared drafts and live SSE updates, explicit chat URLs and browser-local
  navigation. The composer's **+** menu includes Send only, expandable Reasoning and
  Quick templates submenus, and Add images at the bottom. Shift-click on Send also
  saves without generating.
- Phrase-based browser enrollment; actual localhost connections always have
  administrative access. Approved remote browsers share ordinary settings.

## Configuration and data

Use the in-app settings for normal changes. `config.json` is also editable;
restart Jouzetsu after editing it directly. Its sections are `generation`, `ui`, `theme`, `logging`, `access`, and `backends`.
It is a complete, strict, versioned document (`"version": 2`): missing,
unknown, or invalid settings prevent startup rather than being silently changed.
Built-in British-spelling replacements and the theme palette are packaged
separately. `generation.british_spelling_replacements` and `theme` are written
only when you customise them.

Strata support is experimental, validated against [Strata v0.2.30](https://github.com/Niko1221/Strata/releases/tag/v0.2.30).
Install a compatible pack and start its server using Strata's tooling, then add a
**Strata** backend with its API URL ending in `/v1` (for example,
`http://localhost:18090/v1`). Each Strata server exposes one configured model;
Jouzetsu discovers its canonical identity, context window, vision support and
known reasoning dialects, and supports loading, unloading and optional idle
unloading. Change the pack in Strata itself, then refresh models in Jouzetsu.
Use a separate backend connection for each Strata server. Model downloading and
deletion through Jouzetsu are not available for Strata yet.

For authenticated backends, set **API key environment variable** to the name of
a variable available to the Jouzetsu process, such as `STRATA_API_KEY`. Jouzetsu
sends its value as a Bearer token; only the variable name is saved. Restart
Jouzetsu after changing the variable's value. Leave the field empty for servers
that do not require authentication.

Vision models are marked in model selectors. Images stay with their original
user message in later requests, regeneration, continuations. User attachments require a model with confirmed vision support;
switching to a text-only model blocks generation until a compatible model is
selected. Editing a caption preserves its images.

On Android, tap the message box and select an image from Gboard's clipboard.
Chrome needs **Enable IME media insertion** for keyboard images. If Gboard
rejects the paste, check `chrome://flags/#enable-android-media-insertion`
or use **+ → Add images**.

Uploaded and generated images share a grid of square, centre-cropped previews.
Select a preview to see the uncropped original in a full-screen viewer.
Swipe or use the arrow keys to cycle through that message's images.
Tap, pinch, scroll or use **+** and **−** to zoom, then drag to pan.
**Fit** resets the view. **Download** saves the selected original.
The trash button beside **Download** asks for confirmation before removing
the selected image from that message. The viewer advances to the next image,
wrapping to the first if needed. Deleting the only remaining image closes the
viewer and keeps the caption or removes an empty message. For generated images,
the prompt then becomes a normal assistant message included in future requests.
Press **Esc** or use **Close** to return to the conversation.

Originals and small previews live in `data/images/`. Identical uploads and
generated images share files. Removing an attachment or message, truncating
a chat or regenerating an image deletes both files after the last reference
is gone. Drafts, forks and chats in recoverable trash keep shared files
available. Cleanup waits for active transfers to finish and only affects
Jouzetsu's local files.

Initial limits allow 32 images per message, 64 MiB per image, 512 MiB per
upload, and 100 million pixels per image. The upload policy is centralised
in `ImageLimits` for future settings.
Chat documents use schema version 10, including backend profiles, generation
attribution, image settings, sources, crops and ratio locks, independent
transcript and draft revisions, and submission receipts.
Current chat and character documents reject unknown fields and incorrect JSON
types, including nested messages, images, and profile fields. Historical chat
versions and unversioned characters pass through explicit migrations before
the same validation. Invalid and future-version files remain isolated in place
and protected from overwrite. Loading never rewrites a document; saving a
migrated document writes its current schema. Character v1 still permits an
omitted preset selection, which defaults to an empty selection.
Persisted document IDs must be alphanumeric, message IDs must be unique, and
text must be valid UTF-8. Saves validate finite numbers, encode the complete
batch, and check deletion IDs before changing files.
After the first successful assistant reply is saved, the same model generates
a short chat title. Manually named chats retain their titles. The refresh button
beside the title in chat settings generates a new title from the full visible
conversation using the currently selected model. Generated titles retain the
48-character limit and ellipsis; title requests never enter the transcript.
WebP originals are sent to LM Studio as lossless PNG images to work around the
0.4.26 compatibility endpoint rejecting WebP data URLs.

### Generating images with ComfyUI

In a chat, choose **+ → Generate image**, select a workflow, enter a prompt
and press **Generate**. Your chat draft and model stay unchanged. The prompt
and images stay together across reloads and forks. Expand **Image prompt**
below the message to read the prompt. Generated entries are excluded from
subsequent chat and title requests, so this works with a text-only chat
model or without a chat backend.

The dialog saves your selected workflow, prompt and settings with the chat
across devices, even if you close it without generating. Without a draft,
it starts with the chat's most recent generated image and a random seed.
If the workflow is unavailable, your prompt stays editable. Expand **Negative
prompt** to edit what to avoid, or **Sampling** for the workflow's other
settings. The batch buttons follow the workflow's limits. **Reset settings**
restores the workflow defaults, including the negative prompt, and centres
the frame at the default output shape. It keeps the main prompt and source.

**Resolution** groups width and height when the workflow exposes a single
pair. Type pixels directly or paste a size like `1920 × 1080` into either
field. Jouzetsu rounds to the nearest allowed value when you leave a field.
Clearing an unfinished edit restores the previous size. The draft saves
the corrected pixels even while you're typing.

- Pick a shape from the shortcut buttons or open the ratio list for more
  shapes and custom ratios like `5:3`. This keeps about the same pixel count
  and locks the shape. **Locked** links the fields. Click it to edit them
  independently. **Swap** reverses the orientation.
- **Size presets** offers common pixel sizes and megapixel targets. Pixel
  presets set both dimensions and lock their ratio. Megapixels keep the
  current shape. As in ComfyUI, 1 MP means 1024 × 1024 pixels.
- **Undo** reverses the last size change. **Reset** in the Resolution
  section restores just the workflow's size. Switching workflows carries
  the current size across, rounded to the new limits.

The draft remembers the requested ratio separately from the rounded pixels.
For example, 1920 × 1080 becomes 1920 × 1088 with a 16-pixel increment.
The lock still follows 16:9 after reloading. Older drafts start unlocked.

Paired workflows appear once in **Generate image**.
Leave **Source image** empty for text-to-image. Choose an image from this
chat, upload one, or paste or drop one into the dialog to switch to
image-to-image. **Remove source** switches back. Compatible settings carry
over. Settings with different defaults, such as denoise, stay separate
while the dialog is open. Only the active mode's settings are saved in the
draft. Image-only workflows still require a source.

Adding or replacing a source matches its shape at roughly the current
pixel count. **Match source ratio** reapplies that shape. **Match source
size** also uses its pixel dimensions, subject to workflow limits. Removing
the source keeps the edited size. For workflows that scale the source by
megapixels, the panel estimates the output dimensions from the selected
region's proportions.

The **viewfinder** starts with the whole image. Change the output shape or
zoom in to crop. Drag the frame, tap outside it to reposition it, or focus
the image and use the arrow keys to move by one pixel (Shift for ten).
**Grid** toggles a rule-of-thirds guide. **Reset crop** beside the zoom slider
restores the full image and its proportions. The dimensions below the
preview describe the selected source pixels, before the workflow scales
them. Toggling the ratio lock leaves the frame in place. The draft saves the
selection across reloads and devices.

The source stays with the image draft and generated result, independently
of the message composer. Switching workflows keeps the source in the draft
until you replace it or choose **Remove source**. Only workflows with an
image input receive it.
With the full image selected, **Generate** sends the original file to the
selected ComfyUI server. With a crop, Jouzetsu reads the original in its
display orientation and sends only the selected pixels as a PNG. Its filename
is the digest of the cropped PNG. If an older photo has its width and height
reversed, upload it again to refresh the dimensions before cropping.
ComfyUI can retain uploaded files in its `input/jouzetsu/` directory after local deletion.
Removing an image from the transcript leaves the file available while a
draft, result, fork or recoverable chat still uses it.

**Message details** shows the workflow, output resolution, source crop, settings and
actual seed used. Generation time includes ComfyUI queueing and execution
and excludes downloads. **Regenerate image** uses the original prompt and
recorded controls, source and crop with a fresh seed. It replaces the entire batch in place
only after the replacement is saved. The dialog draft stays unchanged.
Regeneration requires the workflow to be available and use `{{seed}}`.
It runs the currently installed graph. Older images without recorded
settings use its defaults.

#### Connect to ComfyUI

Start [ComfyUI](https://github.com/Comfy-Org/ComfyUI). Jouzetsu supports
ComfyUI 0.50.0 and uses a separate ID for each job.

1. Select **Backends → + New Backend → ComfyUI (images)**.
   Enter the server address as seen from the Jouzetsu host.
   For a local server, use `http://127.0.0.1:8188`. The `/api` suffix is optional.
   If the server requires an API key, enter the name of the environment variable
   that contains the key.
2. Put trusted ComfyUI **API format** JSON graphs in `data/comfyui/` under
   the Jouzetsu application home. Each filename without `.json` names a
   workflow. The [FLUX.2 Klein 4B example](examples/comfyui/FLUX.2%20Klein%204B.json)
   uses four steps at 1024 × 1024. Install the [distilled weights, text encoder and VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/main/split_files)
   in ComfyUI's corresponding model folders, keeping the filenames used in
   the example.
3. Open the ComfyUI backend and press **Refresh workflows** after adding
   or changing files. All enabled ComfyUI connections use this directory.
   The panel lists invalid files and keeps valid workflows available.
   Use unique JSON keys and finite numbers. If the directory can't be
   read, fix its permissions and refresh before submitting new requests.
   Queued jobs keep the workflow captured at submission, even if you
   edit or rename its file.
   ComfyUI checks installed nodes and weights when it receives a job.

To pair two workflows on the same server, name them `Name.json` and
`Name - Image to image.json`. Only the second graph should use `{{image}}`.
The dialog uses the first workflow's display name. Saved results and
regeneration still refer to the exact graph used.

For custom workflows, set the entire value of a text input to
`"{{prompt}}"`. Set seed inputs to `"{{seed}}"` to expose one shared
**Seed** field. Leave it blank for a random seed on each run or enter an
integer from 0 to 9007199254740991. Numeric seeds in the graph stay fixed.
Use **Preview Image** or **Save Image** to return results. Jouzetsu copies
the output into its image store using the same validation and size limits
as uploads. ComfyUI may also retain its own history and output files.
If ComfyUI rejects part of a workflow, Jouzetsu cancels that job and
leaves the transcript unchanged. Once ComfyUI accepts a job, Jouzetsu retries
a timed-out status check twice before requesting cancellation. A successful
check resets the retry count. Retries share the original 30-minute deadline
and never resubmit the workflow.

#### Check job progress

Open **Backends → ComfyUI → ComfyUI queue** to see all active server jobs
in execution order. The list updates automatically. It shows job IDs,
submission times and workflow names when available.

The chat shows **Local** before Jouzetsu submits a queued job.
**ComfyUI** shows the position in the server queue. Both queues start at 1.
The server count includes running jobs.

- The stage label shows the current operation, such as **Sampling**,
  **Decoding** or **Upscaling**. Other nodes can show **Processing**.
- The first timer shows the time in this stage. The second shows total time.
- **ETA** shows the estimated time left in this stage. Jouzetsu needs two
  completed steps to calculate it. The estimate resets when the node or
  total step count changes, or when the counter restarts.

Jouzetsu receives progress and previews over the ComfyUI WebSocket.
If the connection stops, the ETA disappears. Jouzetsu continues to check
the job over HTTP. Only the final images become chat attachments.

#### Preview a batch

ComfyUI 0.50.0 normally previews the first image only. To see the whole batch
in one grid, install the extension on the ComfyUI server.

1. Copy [jouzetsu_batch_preview.py](deploy/comfyui/jouzetsu_batch_preview.py)
   to `ComfyUI/custom_nodes/`.
2. Wait until the queue is empty and all jobs have finished.
3. Restart ComfyUI.

The grid fits the server's preview size. It applies only to Jouzetsu's
automatic RGB previews. Each output image stays separate.

#### Stop a job or release memory

**Stop** cancels just the selected job. Open **Message actions (+)** to
release memory without sending your draft.

- **Free VRAM** is available when the selected workflow's ComfyUI server
  is online and idle. After confirmation it asks the server to release all
  cached models, including those used by other clients. You can also find
  this action in **Generate image** and **Backends → ComfyUI**.
- **Unload** releases the selected chat model when it is loaded and has no
  queued or running jobs. The model stays selected for your next message.

#### Workflow controls

Jouzetsu detects width and height (64–4096 in steps of 8, or 16 for SD3
and FLUX.2 latent nodes), batch size
(1–32), steps (1–150), CFG (0–100) and denoise (0–1) on supported empty
latent, ImageScale, RepeatLatentBatch, KSampler and scheduler nodes. Shared `PrimitiveInt` or
`PrimitiveFloat` inputs appear once and keep their graph connections. A
shared control uses the range allowed by all the connected automatic controls.
Values outside automatic ranges stay fixed unless you override the limits.

Add `jouzetsu` inside a node's `_meta` to customise its inputs. For example,
this fragment of a KSampler node narrows the step range, hides denoise
and adds a sampler menu.

```json
{
  "_meta": {
    "jouzetsu": {
      "steps": {"label": "Sampling steps", "min": 1, "max": 80, "step": 1},
      "denoise": false,
      "sampler_name": {"label": "Sampler", "choices": ["euler", "heun"]}
    }
  }
}
```

Each key names an existing input. Its JSON value supplies the default
and type. Use `{}` to expose a number or boolean, `false` to hide a
control, and a list of `choices` containing the default for text. Use a
decimal literal such as `1.0` for fractional values. Define a shared
primitive once, on its `value` or a connected input. Refresh workflows
after editing. Jouzetsu validates the defaults at discovery and the
submitted values before queueing. It strips the local definitions before
sending the graph to ComfyUI.

To expose a source-based size in megapixels, add an explicit `megapixels`
control with a positive minimum, maximum and step to an
`ImageScaleToTotalPixels` node with a decimal default. The size estimate
uses the node's fixed `resolution_steps` and recognises a `LoadImage` source
connected directly or through `JoinImageWithAlpha`. Both numeric inputs can
come from primitive nodes. Adjustable step sizes and megapixel controls
shared with another scaler or automatic control keep their ordinary fields.
The lists of ratios, sizes and megapixels live in
[image-sizes.js](jouzetsu/web/static/app/image-sizes.js).

Use `"{{negative_prompt}}"` for an editable negative prompt. It starts empty
unless one of the bound inputs declares a default. Clearing the field sends
an empty string. For example, a negative conditioning node could use

```json
{
  "class_type": "CLIPTextEncode",
  "inputs": {"clip": ["1", 1], "text": "{{negative_prompt}}"},
  "_meta": {"jouzetsu": {"text": {"default": "blurry, watermark"}}}
}
```

Use `{"class_type": "LoadImage", "inputs": {"image": "{{image}}"}}` for
image-to-image workflows. All such nodes share one required source. Connect
the image through **ImageScale** and **VAEEncode** to the sampler's latent
input for denoising, or to **ReferenceLatent** for a reference-guided edit
model such as FLUX.2 Klein. Use **RepeatLatentBatch** after encoding to
expose a batch size for denoising. The graph determines cropping, scaling
and how the sampler uses the source.

The [SDXL image-to-image example](examples/comfyui/SDXL%20Image%20to%20image.json)
uses a centre crop and starts at 0.65 denoise. Set `ckpt_name` to the
installed SDXL checkpoint filename. Lower denoise keeps more of the source.

### Rewrite checkpoint: Gate 3 browser integration

`InferenceRuntime` is now the sole owner of chat/configuration commands and
inference jobs. The FastHTML browser application uses explicit chat IDs and
committed revisions for every transcript/settings edit, and independent revisions
for the message and image drafts. When a stale edit is rejected, locally typed
text remains in the browser for manual resolution. There is no automatic merge.

Each chat has a stable `/chats/<id>` URL. Selection, history, scroll position and
open panels belong to the browser, and browsing never writes a global selection.
Returning to `/chats` restores that browser's last-opened chat using a persistent
navigation cookie. Missing/deleted selections fall back to an available chat;
explicit bookmarked chat URLs take precedence. This cookie grants no access.
The shared transcript, draft, generation status and ordinary settings synchronise
through SSE. Reconnecting refreshes state without submitting a generation.
Draft notifications refresh only the composer. A committed-revision mismatch
falls back to a full refresh; streamed output and status continue to update.
The Thinking disclosure keeps its open/closed state while reasoning updates and
resets when generation ends. Pending replies show pulsing dots. Regeneration
keeps the existing reply visible with a rail pulse that reverses direction until
replacement text starts streaming.

Sending a message or saving an edit to a user message returns you to the
bottom. A streaming reply scrolls up until its first line reaches the top of
the chat. Scroll to the bottom to keep following new text, or scroll up to
hold your place.

Right-click a message on desktop, or press and hold it on a touchscreen, to open
Copy, Message details, and Fork chat. Moving a touch cancels the long press so
scrolling remains available.

Backend forms carry a fingerprint of the configuration they displayed. Conflicting
saves return HTTP 409 and keep locally edited values for manual resolution.

The Gate 3 corrective profile used 160 messages (163,890 transcript characters),
two Chromium browsers and eight shared draft updates on desktop loopback:

| Draft refresh measurement | Before | After |
| --- | ---: | ---: |
| Full transcript renders | 16 | 0 |
| Combined fragment response bytes | 12,621,696 | 92,080 |
| Mean request duration, browser 1 / 2 | 176 / 125 ms | 3.4 / 2.7 ms |

The new path used 16 composer renders. Resource Timing response bytes fell by
99.3%; these are desktop measurements, not Raspberry Pi performance guarantees.
Browser regressions check unchanged transcript nodes and draft conflict/attachment
preservation without timing thresholds.

Fresh installs have no backend. Add one in **Backends → + New Backend**, register
or discover models, choose its default profile, and optionally select it as the
new-chat default. Each chat keeps an independent profile for each backend it has
used. Changing defaults affects new chats and explicit profile resets. Removing a
backend retains historical IDs, attribution and chat profiles. Generic backends
have no native load/unload controls. Unknown vision support blocks chat requests with image attachments;
unsupported/unknown sampling parameters remain stored and are marked inactive.
No credentials or arbitrary generation parameters are exposed.

LM Studio models with known reasoning options show a Reasoning submenu in the
composer's **+** menu. Choose the model default, Automatic, or an advertised
option; the selection persists in the chat until changed or the model changes.
Set per-model reasoning defaults by opening a model card in **Backends**. If discovery does not
provide options, configure them in that dialog. Automatic leaves the choice
to LM Studio. Message details records the requested level or a level reported by
the server. LM Studio's Chat Completions handling can vary by model and version.

LM Studio backends also offer an experimental **Responses** chat API in their
backend settings. Chat Completions remains the default. Responses sends the full
Jouzetsu transcript and images on each request with server-side storage disabled;
edits, forks, regeneration, and continuation continue to use Jouzetsu's saved
history. It streams reasoning separately and maps Off/On to `none`/`medium`.
Model and LM Studio versions can differ in how they apply reasoning effort.
Changing the API is blocked while that backend has queued or active work.
Responses is blocked unless LM Studio confirms truncation is disabled; it does
not fall back to Chat Completions. The tested LM Studio version reported automatic
truncation despite the request, so Responses is blocked on that version. Chat
Completions also silently omitted older messages when its context limit was reached.

Ollama can be added as a backend using its server URL, usually
`http://127.0.0.1:11434`. Jouzetsu discovers local models and their advertised
vision and reasoning controls, streams thinking separately, and disables both
history truncation and context shifting. Ollama 0.14.0 or later is required for
these context controls. Jouzetsu loads models as needed, shows loading separately
from prompt processing, and lets Ollama manage their lifetime. It can display loaded models and load or
unload them manually. Set idle unload minutes in the backend settings; a blank
field keeps models loaded until manually unloaded or Ollama needs the memory.
The setting applies on the next load or generation. Reasoning values outside Jouzetsu's supported
Off, On, Low, Medium, High and Max choices are not exposed.

If generation returns HTTP 404, check that the selected model is present in the
running Ollama server's model directory. A system service can use a different
directory from a manually started server. Saved model entries and aliases remain
visible in Jouzetsu when discovery no longer reports them.

Missing models use a warning icon in pickers, model cards and the composer.
Generation is blocked while the selected model is confirmed missing.
Unsupported or failed discovery leaves availability unknown;
manually registered models on generic APIs can still generate.
The refresh icon's result distinguishes connectivity, model count and an
unavailable default. Backend status icons expose the same details in tooltips.

LM Studio and Ollama backends can download public, ungated GGUF models from
Hugging Face. Open **Backends → Download model from Hugging Face**, paste a
repository URL or `owner/model`, and choose **Check repository**. Select a
quantization and start the download. Shown sizes cover GGUF weights; the backend
may fetch additional files. Repositories must have recognised quantization names
and one model per quantization; split GGUFs must include every shard.
Repository checks reject known Strata runtime packages and exclude named companion
files and adapters. They do not certify runtime compatibility. Follow the model-card
link to check requirements for your backend and its version before downloading.
Failed checks clear the previous download selection.
Overlapping checks keep the latest result, and download forms reject superseded selections.
Ollama download tags retain filename modifiers such as `-imat` while the selector
shows the quantization name.
The selected backend downloads into its own model store, including when it runs
on another machine. Progress and errors remain available when you close and
reopen the dialog, and successful downloads refresh the model list automatically.
One download runs per backend, independently of chats. Ollama downloads can be
cancelled and retried; LM Studio's API exposes progress but no cancellation, so
manage paused downloads in LM Studio. Restarting Jouzetsu stops progress tracking;
the backend may continue downloading. Use **Refresh models** to discover completed
downloads after a restart. Search and authenticated repositories are not supported.

Ollama model details include **Delete**, with confirmation, to remove that model
from the backend's storage. Deletion is blocked while the model has queued or
active work, or a model download is running. Deleting a default model clears the
backend's default; existing chats retain their history and model selections.
If saving settings fails after deletion, **Refresh models** retries the cleanup.
LM Studio and generic APIs do not expose model-file deletion.

Use the installed service manager for managed backends rather than launching a
second server under another account. For Linux Ollama, use
`sudo systemctl start ollama.service` (or `restart` when needed), and inspect
`systemctl show ollama.service -p Environment` for its model directory. A manual
`ollama serve` can create a separate model store under the current user's home.

Generation failures are recorded in `system.log` and `error.log` with backend,
model and job IDs, an error category and a safe explanation. Discovery failures
also include their explanation. These diagnostics omit prompts, reasoning and
backend response bodies.
Successful discovery logs the backend URL, advertised server version when
available, discovery support and model count at startup and when these change.

**Access & Logs** is available from localhost. Set an approval phrase there and
enter it in each new remote browser. The phrase is the sole enrollment path;
localhost administrators can revoke devices but cannot directly approve them.
Failed phrase attempts have a bounded, in-memory per-peer cooldown. Revocation
blocks subsequent requests and ends existing SSE connections. Forwarded headers
are not trusted by the bundled server (`proxy_headers=False`).

Undo, continuity review, host monitoring and the in-app process Exit control have
been removed. This checkpoint uses fresh versioned data; aggregate chat-store
migration is not supported. Gate 4 deployment is documented in
[`deploy/README.md`](deploy/README.md), with acceptance results in
[`deploy/GATE4.md`](deploy/GATE4.md).

The service locks committed chat data as soon as a job is accepted, including
queued/loading work. Drafts remain editable. Jobs and errors are memory-only;
each job owns its lifecycle transitions, cancellation intent, errors and live
output. Chat sessions derive generation state from that job and retain only its
status/error result after release. Request preparation and native model
maintenance are separate from document-command orchestration.
Caller cancellation does not cancel server-owned generation. Completed,
interrupted, and deliberately cancelled text is saved before publication.
Reasoning alone never creates or replaces an assistant response. Attribution
retains backend/model identities and label snapshots after renames or deletion.
Repeated submission IDs return their persisted message IDs without regenerating,
even after a message is edited or deleted.
Once a submission is accepted, its save and generation acceptance finish despite
caller cancellation. Intentional shutdown still suppresses a new generation.
Continue creates a separate assistant message, preserving the preceding response.
Regenerating a continuation keeps the preceding history and its synthetic
Continue prompt; cancelled or interrupted output is retained in the new message.

Manual models on generic backends can generate despite unsupported, malformed,
or unavailable discovery endpoints. Discovery errors remain visible through
`discovery_error()` and status notifications; they do not erase cached metadata
or establish that inference is offline. Connection failures still mark a backend
offline, and chat requests with user images still require known vision support. Native LM Studio
management continues to require its native inventory.

Stopping waits up to two seconds for completion, then reports a timeout if work
remains. The chat lock and backend slot stay held until the adapter terminates and
finalisation completes; late output after cancellation is ignored. An adapter
that never terminates can require process recovery. A timeout never forcibly
releases its resources or starts another job in its occupied slot.

Streaming previews never enter persisted transcripts. A failed final save keeps
the preview and chat lock; `retry_save()` retries persistence without inference.
An uncertain filesystem commit instead requires storage recovery and restart,
as enforced by Gate 1's write guard. Deferred draft errors are exposed through
`PersistenceController.chat_write_error` and status notifications. Draft writes
wait 1.5 seconds after activity pauses in each chat, with a ten-second continuous-typing bound,
and flush during shutdown. JSON encoding and durable filesystem operations reuse
the existing worker executor and serialised write boundary.

These service operations write one chat document or the configuration, without
updating a global active chat. They introduce no multi-file transaction. A crash
can leave newer cached backend metadata beside an older chat; historical IDs and
profiles remain recoverable. There is no persisted chat selection and therefore no chat/configuration pair
to commit during chat creation or deletion. `shutdown()` stops accepting commands, drains accepted
commands and jobs, flushes drafts, and then closes adapters. It returns false if
work cannot finish within its shutdown window, output remains unsaved, or cleanup
fails. In-flight resources remain available after a timeout; callers must report
the outcome and can retry shutdown after pending work finishes. Adapter cleanup
failures are logged and retried without rejecting an already committed edit.

**Backends** and **Global settings** are utility cards on the homepage.
**Access & Logs** appears alongside them when using localhost.
These open full pages at `/backends`, `/settings`, and `/access`; each page links
back to the homepage through the Jouzetsu logo. Tabs stay in the URL for bookmarks
and browser history. Individual model editors remain dialogs within Backends.
Each connection has a tab with model cards; opening a card shows its configuration
and load/unload actions. Only loaded models have an Unload button on their card.
Backend connection settings and defaults are in the collapsible Backend settings section.
Connection and chat defaults are grouped, with backend-specific URL examples when
adding a connection. The dialog header keeps Close and backend navigation visible;
New Backend stays pinned when tabs overflow. Model actions show progress and keep
their success or error feedback inside the active dialog.
Global Settings separates Behaviour and Appearance. Appearance retains
the existing App, User, Assistant and System colourways, automatic shades,
light/dark mode, icon colours and semantic message-action colours (the default).
Interface icons use locally bundled Phosphor SVGs; their licence and source
details are in `jouzetsu/web/static/icons/`. Generation errors use the System
colourway with a top accent rail.

Useful environment overrides:

- `JOUZETSU_HOME` — application home
- `JOUZETSU_HOST` / `JOUZETSU_PORT` — listen address and port
- `JOUZETSU_LOG_LEVEL` — `DEBUG`, `INFO` (default), or `WARNING`
- `JOUZETSU_SHARED_FILES=true` — save application documents with group read/write
  access (`0660`); the default `false` keeps them owner-only (`0600`). Use a
  dedicated shared group and setgid directories; this does not change ownership.

The application home contains `config.json`, `data/chats/`,
`data/characters/`, `data/character-presets/`, and `data/logs/`. Deleted
chats move to `data/chats/trash/`. Invalid chat/character files are isolated in
place and logged; other valid documents remain usable. They are not moved,
overwritten, repaired or deleted automatically. Add custom empty-chat
messages to `data/empty-chat-messages.txt`, one line per message.

Add name suggestions to `data/character-names.json`. The file supplements the
built-in pools by default, accepts an empty pool when you only want to add one
name part, and uses this shape:

```json
{
  "schema_version": 1,
  "given_names": ["Ayla"],
  "family_names": ["Khan"]
}
```

Set `"disable_vanilla": true` to use only the supplied names instead. In this
mode, both pools must be non-empty so each randomise button remains usable:

```json
{
  "schema_version": 1,
  "disable_vanilla": true,
  "given_names": ["Ayla"],
  "family_names": ["Khan"]
}
```

Malformed custom name files are ignored with a visible editor warning and a log
entry, so the built-in randomiser remains available.

Custom character preset packs are JSON files in `data/character-presets/`.
They are data only and are never executed; malformed packs are skipped and
reported in the character editor and logs.

### Persistence boundaries and recovery

Committed chat edits, new/forked/character-based chats, deletion,
settings, and character changes save before publishing authoritative state or
notifying browsers. Existing chat/message and shared configuration references
are retained when saved candidates are applied. Generation acceptance saves its
initial transcript before starting an inference stream. Generation output is
transient while streaming and is saved on completion or cancellation.

Draft text and new attachments publish to the shared in-memory draft immediately
and are written through ordered, coalesced persistence. Removing attachments
saves the draft before cleaning up files. The browser serialises its
text, attachment and submission requests against that draft revision. Rejected
image uploads stay in the browser for retry/download. A failed deferred disk
write is visible with a retry action; recent drafts can still be lost in a crash.

Runtime JSON serialisation, writes, moves and synchronisation use the existing
worker pool. Per-chat locks cover candidate preparation through durable
publication, and one configuration lock covers all settings/backend writes.
The writer lock orders drafts and committed/configuration writes. Readers and SSE
can run while storage is busy. Accepted submissions finish saving and accepting
inference independently of caller cancellation; shutdown still rejects new work.
Startup loading remains synchronous before requests are accepted.

Separate JSON files are **not a transaction**. Chat lifecycle operations now write
only the affected chat document, leaving no active-selection/configuration write
to fail afterward. Deletion of the last chat leaves an empty workspace; a new
chat is created only on request. Backend metadata/configuration and independent
chat documents may still reflect different moments after a crash. Stable IDs,
retained profiles and saved attribution preserve recoverability without rollback
or a transaction engine. A missing preview can be rebuilt from its verified
original; missing originals keep their references, show an unavailable placeholder
and block inference.

Each replacement syncs file contents before rename and its destination directory
afterward. Newly created directories sync their parent entries; existing
directories need no extra parent sync. Moves confirm both affected directories,
and removals confirm their parent. A post-mutation sync failure raises
`CommitUncertainError` and blocks subsequent writes to the affected document in
that store instance. Do not treat it as a safe rejection or blindly retry it:
stop the application, inspect the active JSON/configuration and recoverable
trash, reconcile the intended state, then reopen the stores. These guarantees
assume one Jouzetsu process owns the application home; external edits require a
restart. Actual power-loss durability still depends on the filesystem and
storage device honouring synchronisation.

## Network safety

Jouzetsu is a single-user shared workspace, not a multi-user system. Its device approval is a convenience gate for trusted browsers. The
built-in server is HTTP-only: keep it on localhost, a trusted LAN, or a
private network such as Tailscale. Do not expose the application port directly to
the public internet. Deployment and maintenance instructions are in
[`deploy/README.md`](deploy/README.md). Its web port is restricted by a separate
nftables table to loopback and the trusted home LAN; binding to `0.0.0.0` alone
does not enforce that restriction.

## Raspberry Pi deployment

The Pi deployment runs Jouzetsu on port **6900** under a dedicated non-login
`jouzetsu` account. All application files, the ARM Python installation, virtual
environments, configuration, data, caches and temporary files live under
`/srv/projects/jouzetsu` on an SSD. The configured deployment administrator can
edit project files normally. The OS can remain on SD.

Copy `deploy/local.example.toml` to the Git-ignored `deploy/local.toml` and fill
in your SSH alias, administrator account, LAN interface and trusted subnet.
After initial setup, commit your changes and keep the checkout clean, then
preview or deploy that commit:

```sh
bash deploy.sh --dry-run
bash deploy.sh
```

The deployment helper requires a clean Git checkout and transfers code exported
from the selected commit. It stops the service, installs frozen ARM-native
dependencies and systemd configuration, restarts, and checks readiness. A
successful deployment records its full commit and UTC time in
`/srv/projects/jouzetsu/deployment.json`. It protects production configuration, data and
virtual environments and never transfers the desktop's `config.json` or `data/`.
An unsuccessful update stops with an error and needs manual attention; there is
no automatic rollback. See the deployment guide for first-browser approval,
offline inference, logs, SSD mount dependencies and future Tailscale access.

## Development

Run the checkout manually, using its root for local configuration and data:

```sh
uv sync --frozen --group dev
uv run jouzetsu --home .
```

The server runs in the foreground; Ctrl+C shuts it down and flushes pending
drafts. The listen port comes from the local `config.json` (8080 on a fresh
configuration). Run one instance per application home; the data-directory lock
prevents duplicate instances. Local archives under `archives/` are ignored by Git.

Development checks:

```sh
uv run --group dev playwright install chromium
uv run --group dev pytest -q
uv run --group dev ruff check .
uv run --group dev basedpyright
npx --package=typescript@6.0.3 tsc -p jsconfig.json
```

The last check runs TypeScript on the browser JavaScript without emitting files.
With TypeScript already installed, use `tsc -p jsconfig.json` directly. Running
Jouzetsu requires no Node.js installation or JavaScript build.

The focused Playwright tests run with the normal pytest suite and cover the
browser-only state transitions that the fast HTTP and unit tests cannot see.

`uv run python -m scripts.smoke_server` starts a temporary smoke-test server.
`uv run python -m scripts.e2e_stream` exercises streaming against the LM
Studio configuration in `config.json`.
