import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";

const MAX_PDF_BYTES = 50 * 1024 * 1024;
const MAX_DATA_URL_LENGTH = 3_000_000;

export async function openPdfDocument(file) {
  if (!file) {
    throw new Error("No PDF file selected.");
  }
  if (file.size > MAX_PDF_BYTES) {
    throw new Error(`'${file.name}' exceeds the 50 MB PDF limit.`);
  }

  const pdfjs = await import("pdfjs-dist");
  if (pdfjs.GlobalWorkerOptions.workerSrc !== pdfWorkerUrl) {
    pdfjs.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;
  }

  const data = new Uint8Array(await file.arrayBuffer());
  const loadingTask = pdfjs.getDocument({ data });
  const pdf = await loadingTask.promise;
  const pageCache = new Map();

  return {
    name: file.name || "document.pdf",
    size: file.size,
    numPages: pdf.numPages,
    async renderPage(pageNum, maxDim = 1600) {
      const num = Math.max(1, Math.min(pageNum, pdf.numPages));
      if (pageCache.has(num)) {
        return pageCache.get(num);
      }

      const page = await pdf.getPage(num);
      const baseViewport = page.getViewport({ scale: 1 });
      const longestSide = Math.max(baseViewport.width, baseViewport.height, 1);
      const scale = Math.min(2.2, maxDim / longestSide);
      const viewport = page.getViewport({ scale: Math.max(scale, 0.5) });

      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(viewport.width));
      canvas.height = Math.max(1, Math.round(viewport.height));
      const ctx = canvas.getContext("2d", { alpha: false });
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      await page.render({ canvasContext: ctx, viewport }).promise;
      page.cleanup();

      let dataUrl = canvas.toDataURL("image/png");
      if (dataUrl.length > MAX_DATA_URL_LENGTH) {
        dataUrl = canvas.toDataURL("image/jpeg", 0.92);
      }
      pageCache.set(num, dataUrl);
      return dataUrl;
    },
    async destroy() {
      pageCache.clear();
      await pdf.destroy().catch(() => {});
    },
  };
}
