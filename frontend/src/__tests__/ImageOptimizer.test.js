import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MAX_CLIENT_DIMENSION, optimizeImageForUpload } from '../utils/imageOptimizer';

describe('optimizeImageForUpload (Stage 1 browser pre-upload resizing)', () => {
  const originalCreateImageBitmap = globalThis.createImageBitmap;
  const originalCreateElement = document.createElement.bind(document);

  afterEach(() => {
    globalThis.createImageBitmap = originalCreateImageBitmap;
    vi.restoreAllMocks();
  });

  function mockBrowserCanvas({ width, height, alphaPixel = 255 }) {
    globalThis.createImageBitmap = vi.fn().mockResolvedValue({
      width,
      height,
      close: vi.fn(),
    });

    const mockCtx = {
      imageSmoothingEnabled: false,
      imageSmoothingQuality: 'low',
      drawImage: vi.fn(),
      getImageData: vi.fn(() => ({
        data: new Uint8ClampedArray([10, 120, 20, alphaPixel]),
      })),
    };

    const capturedToBlob = [];
    vi.spyOn(document, 'createElement').mockImplementation((tag) => {
      if (tag === 'canvas') {
        return {
          width: 0,
          height: 0,
          getContext: () => mockCtx,
          toBlob: (cb, mime, quality) => {
            capturedToBlob.push({ mime, quality });
            cb(new Blob(['resized-bytes'], { type: mime }));
          },
        };
      }
      return originalCreateElement(tag);
    });

    return { mockCtx, capturedToBlob };
  }

  it('keeps images at or below 512px longest side unchanged', async () => {
    mockBrowserCanvas({ width: 512, height: 384 });
    const raw = new File([new Uint8Array(1024)], 'small-leaf.jpg', { type: 'image/jpeg' });
    const res = await optimizeImageForUpload(raw);
    expect(res.wasOptimized).toBe(false);
    expect(res.file).toBe(raw);
    expect(res.optimizedWidth).toBe(512);
    expect(res.optimizedHeight).toBe(384);
  });

  it('resizes oversized opaque images to <= 512px JPEG at quality 0.90 preserving aspect ratio', async () => {
    const { capturedToBlob } = mockBrowserCanvas({ width: 4000, height: 3000, alphaPixel: 255 });
    const raw = new File([new Uint8Array(4096)], 'phone_photo.png', { type: 'image/png' });
    const res = await optimizeImageForUpload(raw);

    expect(res.wasOptimized).toBe(true);
    expect(Math.max(res.optimizedWidth, res.optimizedHeight)).toBe(MAX_CLIENT_DIMENSION);
    expect(res.optimizedWidth).toBe(512);
    expect(res.optimizedHeight).toBe(384);
    expect(res.file.type).toBe('image/jpeg');
    expect(res.file.name).toBe('phone_photo.jpg');
    expect(capturedToBlob[0]).toEqual({ mime: 'image/jpeg', quality: 0.9 });
  });

  it('preserves PNG format when alpha transparency is present', async () => {
    const { capturedToBlob } = mockBrowserCanvas({ width: 1024, height: 768, alphaPixel: 120 });
    const raw = new File([new Uint8Array(2048)], 'cutout_leaf.png', { type: 'image/png' });
    const res = await optimizeImageForUpload(raw);

    expect(res.wasOptimized).toBe(true);
    expect(res.optimizedWidth).toBe(512);
    expect(res.optimizedHeight).toBe(384);
    expect(res.file.type).toBe('image/png');
    expect(res.file.name).toBe('cutout_leaf.png');
    expect(capturedToBlob[0]).toEqual({ mime: 'image/png', quality: undefined });
  });

  it('rejects images below minimum 32x32 resolution', async () => {
    mockBrowserCanvas({ width: 16, height: 16 });
    const tiny = new File([new Uint8Array(128)], 'tiny.jpg', { type: 'image/jpeg' });
    await expect(optimizeImageForUpload(tiny)).rejects.toThrow(/too small/i);
  });

  it('rejects unreadable/corrupt images when browser decoders fail', async () => {
    globalThis.createImageBitmap = vi.fn().mockRejectedValue(new Error('Invalid image'));
    globalThis.URL.createObjectURL = vi.fn(() => 'blob:mock');
    globalThis.URL.revokeObjectURL = vi.fn();
    const origImage = globalThis.Image;
    globalThis.Image = class {
      set src(_v) {
        setTimeout(() => this.onerror?.(new Error('decode error')), 0);
      }
    };
    try {
      const corrupt = new File([new Uint8Array(64)], 'corrupt.jpg', { type: 'image/jpeg' });
      await expect(optimizeImageForUpload(corrupt)).rejects.toThrow(/corrupted|unreadable/i);
    } finally {
      globalThis.Image = origImage;
    }
  });
});
