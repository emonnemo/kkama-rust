use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};

/// An image attachment pasted from the clipboard.
#[derive(Debug, Clone)]
pub struct ImageAttachment {
    /// Raw PNG bytes (ready for base64 encoding).
    pub bytes: Vec<u8>,
    /// Human-readable label for the transcript (e.g. "clipboard image (1024x768)").
    pub label: String,
}

/// Read an image from the system clipboard.
/// Returns `Ok(None)` when the clipboard holds no image data.
/// Returns `Err` when the clipboard is inaccessible (e.g. headless environment).
pub fn read_clipboard_image() -> Result<Option<ImageAttachment>, String> {
    let mut clipboard =
        arboard::Clipboard::new().map_err(|e| format!("clipboard unavailable: {e}"))?;

    let img = match clipboard.get_image() {
        Ok(img) => img,
        Err(arboard::Error::ContentNotAvailable) => return Ok(None),
        Err(e) => return Err(format!("clipboard read failed: {e}")),
    };

    // Convert RGBA buffer to PNG bytes.
    let width = img.width as u32;
    let height = img.height as u32;
    let rgba: Vec<u8> = img.bytes.to_vec();

    let image_buffer = image::RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| "clipboard image has invalid dimensions".to_string())?;

    let mut png_bytes: Vec<u8> = Vec::new();
    image::DynamicImage::ImageRgba8(image_buffer)
        .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .map_err(|e| format!("failed to encode clipboard image as PNG: {e}"))?;

    let label = format!("clipboard image ({width}x{height})");
    Ok(Some(ImageAttachment {
        bytes: png_bytes,
        label,
    }))
}

/// Build an OpenAI-compatible multimodal user message content array.
/// When `images` is empty, returns a plain string content (backwards compatible).
pub fn build_multimodal_content(text: &str, images: &[ImageAttachment]) -> serde_json::Value {
    if images.is_empty() {
        return serde_json::Value::String(text.to_string());
    }

    let mut content = vec![serde_json::json!({
        "type": "text",
        "text": text,
    })];

    for img in images {
        let b64 = BASE64.encode(&img.bytes);
        content.push(serde_json::json!({
            "type": "image_url",
            "image_url": {
                "url": format!("data:image/png;base64,{b64}"),
            },
        }));
    }

    serde_json::Value::Array(content)
}