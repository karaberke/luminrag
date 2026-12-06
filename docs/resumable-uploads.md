# Resumable uploads

A reader can add files, close the picker and keep using the workspace. The progress row shows bytes sent and bytes confirmed by the server. Once the server has accepted every file, the row switches to the existing ingestion stages. The new materials become searchable after publication.

## Transfer and recovery design

Antigravity Neon and Claude Opus 5.5 reviewed the plan, including lost acknowledgements, cross-tab ownership, and duplicate job admission. The implementation uses these rules.

| Event | Behavior |
| --- | --- |
| A proxy rejects a 4 MiB part with HTTP 413 | Halve the part size, check the server offset and retry. The minimum retry size is 64 KiB. A refusal to admit the whole batch is shown immediately. |
| The connection breaks after bytes leave the browser | Look up the server checkpoint. Resume at its accepted byte. Only confirmed offsets are saved in IndexedDB. |
| A second tab opens | One tab holds a Web Lock and sends parts. The other observes progress and can take over after the first closes. |
| The last tab closes, the device goes offline, or the reader switches workspaces | The originals and checkpoints stay in the browser. An open tab for the same workspace can resume when connected. A manual pause lasts until the reader selects **Resume**. |
| Staging expires after 30 minutes of inactivity | The browser can resend its saved original in the same server workspace generation. Replacing the workspace invalidates the old generation. |
| The final HTTP response is lost | Look up the batch ID to recover its job ID before attempting admission again. If the server has lost the receipt too, ask the reader to check their materials. |
| The job queue is full or credentials need attention | Keep the staged files. Respect the server’s retry interval or ask the reader to reconnect the original provider and models. |
| The last part leaves the browser | Keep the progress bar below 100% until the server acknowledges it. Show processing and publication separately. |

Each part is an independent raw HTTP request. Streaming the whole file in one request would still subject it to the proxy’s request limit. The part endpoints follow tus offset and media-type conventions. Batch creation, workspace restoration and job admission use LuminRAG’s own API. [tus protocol](https://tus.io/protocols/resumable-upload) · [Cloudflare on HTTP 413](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/4xx-client-error/error-413/)

## Server and browser responsibilities

1. **Reserve capacity.** The browser saves the server workspace generation before the first creation request, so a lost creation response cannot move a transfer into a replacement workspace. Validate the ordered manifest, slide flags and file sizes before transferring any bytes. Reserve the declared space for the owning workspace. Both nginx configurations and the hosted request middleware enforce an independent 4 MiB part limit.
2. **Write each part once.** The server reads one bounded part and appends it to the original’s staging path after checking its owner, generation, offset and length. An incomplete part leaves the previous offset intact. There is no whole-file concatenation step.
3. **Hand off to ingestion.** A complete batch enters the existing ingestion pipeline under one job ID. The browser records its intention to finalize before sending the request. Provider credentials travel only with finalization and stay out of the durable journal. The running server retains admitted receipts for 24 hours in the same workspace. A backend restart or eviction can remove the receipt earlier.
4. **Keep the browser responsive.** IndexedDB stores file blobs separately from small transfer checkpoints. The owner sends one slice at a time. The existing HTTP transport supplies workspace identity, authentication and restoration. XHR supplies byte-progress events. Transfer requests do not trigger workspace exports or graph refreshes. [MDN upload progress](https://developer.mozilla.org/en-US/docs/Web/API/XMLHttpRequest/upload)
5. **Preserve originals.** Clear and import invalidate obsolete transfers. Publication replaces a browser original only after its ingestion succeeds. Previously published files stay available during a replacement.

## Limits and release verification

Hosted defaults are **50 MiB per file**, **100 MiB per batch**, and **20 files per batch**. A host can opt into a 128 MiB file and batch and provision a larger workspace for staging and processing. Older clients can continue using multipart. The app discovers the active limits at startup. [Deployment settings](deployment.md)

The end-to-end check used Chromium, the production frontend build, nginx and the hosted ingestion path with a deterministic provider response. It sent a valid 128 MiB PDF through an nginx configuration that accepted 8 MiB on multipart and 2 MiB on the part route. Multipart returned 413. The resumable transfer adapted to 2 MiB parts, recovered a lost acknowledgement, paused at 8 MiB, resumed after the tab was closed, and recovered a lost final response. The browser original, server staging file and fixture had the same SHA-256. One ingestion job published one source and indexed its passage with the original page and citation identity. A portable `.lumin` backup restored the 128 MiB original in a fresh browser profile.

A separate 390-pixel-wide Chromium run used a 1 MiB/s uplink with 65 ms simulated latency. A second tab picked up the 20 MiB transfer after the owner tab closed. Its progress row stayed inside the viewport. Cancelling released the server reservation. The transfer triggered zero workspace exports.

Before increasing the public default, measure peak memory and temporary storage with representative documents under simultaneous use, plus transfer behavior on throttled mobile connections. File size alone does not predict parser or indexing cost. Inline PDF and Word previews have a separate 50 MiB limit. Browser backup limits are 200 MiB compressed and 500 MiB expanded.
