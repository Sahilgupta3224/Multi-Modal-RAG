import base64
import os

from config import OUTPUT_ROOT


def save_images_from_elements(image_elements: list, output_root: str = OUTPUT_ROOT) -> list[dict]:
    os.makedirs(output_root, exist_ok=True)
    image_data: list[dict] = []

    for i, image in enumerate(image_elements):
        img_base64 = image.metadata.to_dict().get("image_base64")
        if not img_base64:
            continue

        img_bytes = base64.b64decode(img_base64)
        save_path = os.path.join(output_root, f"decoded_image_{i}.png")

        with open(save_path, "wb") as f:
            f.write(img_bytes)

        source = getattr(image.metadata, "source", "unknown")
        image_data.append({"path": save_path, "source": source})
        print(f"Saved: {save_path}")

    return image_data
