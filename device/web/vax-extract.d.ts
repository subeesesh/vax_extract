// Types for vax-extract.js (Angular / TypeScript). The result JSON is the server's /api/extract answer.
export interface ExtractorOptions {
  /** Base URL of the vaxextract server; "" when the page is served by it. */
  api?: string;
  /** Where vax-extract.js, vendor/ and models/ are served; default: next to the module. */
  assets?: string;
  /** "off" always uploads the file to the server. */
  device?: "auto" | "off";
  ep?: "wasm" | "webgpu";
  /** WASM threads (needs a cross-origin isolated page); default: CPU cores, at most 4. */
  threads?: number;
  onStage?: (stage: "loading" | "reading" | "extracting" | "uploading") => void;
}

export interface ExtractOptions {
  /** Vaccine names to map the record onto, e.g. ["Rabies", "Parvo"]; empty = extract what's printed. */
  targets?: string[];
  /** true: the whole Result (history, meta) plus the slim payload under `output`. */
  full?: boolean;
  signal?: AbortSignal;
}

export interface ExtractResponse<T = unknown> {
  result: T;
  /** "device": read here, only words were sent; "upload": the file was sent and read on the server. */
  via: "device" | "upload";
  readSeconds?: number;
  /** Why the file was uploaded instead of read here. */
  fallback?: string;
}

export interface Extractor {
  extract<T = unknown>(file: Blob & { name?: string }, opts?: ExtractOptions): Promise<ExtractResponse<T>>;
  /** Start loading the reader (~33 MB, cached after the first visit). */
  warmUp(): Promise<unknown>;
  /** The device reading only (docs/TOKEN_SPEC.md document), without calling the server. */
  readOnDevice(file: Blob & { name?: string }): Promise<unknown>;
  supported(): boolean;
}

export function createExtractor(opts?: ExtractorOptions): Extractor;
