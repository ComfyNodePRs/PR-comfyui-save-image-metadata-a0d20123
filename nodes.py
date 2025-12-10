import os
import json
import datetime
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import folder_paths

class SaveImageWithMetadata:
    """
    Saves images with matching metadata files.
    Combines SaveImage + metadata saving into one node.
    """

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "metadata_format": (["txt", "workflow", "none"], {"default": "txt"}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO"
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def save_images(self, images, filename_prefix="ComfyUI", metadata_format="txt", prompt=None, extra_pnginfo=None):
        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix, self.output_dir, images[0].shape[1], images[0].shape[0]
        )

        results = []
        for batch_idx, image in enumerate(images):
            # Convert image tensor to PIL
            i = 255. * image.cpu().numpy()
            img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))

            # Prepare PNG metadata (embedded in image)
            metadata = None
            if prompt is not None or extra_pnginfo is not None:
                metadata = PngInfo()
                if prompt is not None:
                    metadata.add_text("prompt", json.dumps(prompt))
                if extra_pnginfo is not None:
                    for k, v in extra_pnginfo.items():
                        metadata.add_text(k, json.dumps(v))

            # Generate filename with counter
            filename_with_counter = f"{filename}_{counter:05}_.png"
            img_filepath = os.path.join(full_output_folder, filename_with_counter)
            img.save(img_filepath, pnginfo=metadata, compress_level=self.compress_level)

            # Save metadata file with matching name
            if metadata_format != "none":
                self._save_metadata_file(
                    full_output_folder, filename, counter,
                    metadata_format, images, prompt, extra_pnginfo, filename_with_counter
                )

            results.append({
                "filename": filename_with_counter,
                "subfolder": subfolder,
                "type": self.type
            })
            counter += 1

        return {"ui": {"images": results}}

    def _save_metadata_file(self, folder, filename, counter, format, images, prompt, extra_pnginfo, image_filename):
        """Save metadata file with same base name as image, in metadata subfolder."""
        # Create metadata subfolder
        metadata_folder = os.path.join(folder, "metadata")
        os.makedirs(metadata_folder, exist_ok=True)

        ext = "json" if format == "workflow" else "txt"
        metadata_filename = f"{filename}_{counter:05}_.{ext}"
        filepath = os.path.join(metadata_folder, metadata_filename)

        if format == "workflow":
            # Save only the workflow JSON (loadable by ComfyUI)
            workflow = extra_pnginfo.get("workflow", {}) if extra_pnginfo else {}
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(workflow, f, indent=2, ensure_ascii=False)
        else:  # txt
            metadata = self._build_metadata(images, prompt, extra_pnginfo, image_filename)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(self._format_as_text(metadata))

        print(f"[SaveImageWithMetadata] Saved: {filepath}")

    def _build_metadata(self, images, prompt, extra_pnginfo, image_filename):
        """Build metadata dictionary."""
        metadata = {
            "image_filename": image_filename,
            "timestamp": datetime.datetime.now().isoformat(),
            "image_count": len(images),
            "dimensions": {
                "width": images[0].shape[1] if len(images) > 0 else 0,
                "height": images[0].shape[0] if len(images) > 0 else 0,
            }
        }

        if extra_pnginfo is not None and "workflow" in extra_pnginfo:
            metadata["workflow"] = extra_pnginfo["workflow"]

        if prompt is not None:
            metadata["prompt"] = prompt
            extracted = self._extract_common_settings(prompt)
            if extracted:
                metadata["settings"] = extracted

        return metadata

    def _extract_common_settings(self, prompt):
        """Extract commonly used settings from the prompt."""
        settings = {}
        positive_node_id = None
        negative_node_id = None

        for node_id, node_data in prompt.items():
            if "inputs" not in node_data:
                continue
            inputs = node_data["inputs"]
            class_type = node_data.get("class_type", "")
            class_lower = class_type.lower()

            # Find KSampler to trace positive/negative connections
            if "sampler" in class_lower or "ksampler" in class_lower:
                for key in ["seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"]:
                    if key in inputs and key not in settings:
                        settings[key] = inputs[key]
                if "noise_seed" in inputs and "seed" not in settings:
                    settings["seed"] = inputs["noise_seed"]

                if "positive" in inputs and isinstance(inputs["positive"], list):
                    positive_node_id = str(inputs["positive"][0])
                if "negative" in inputs and isinstance(inputs["negative"], list):
                    negative_node_id = str(inputs["negative"][0])

            # Model loaders
            if any(x in class_lower for x in ["checkpoint", "unetloader", "diffusionmodel"]):
                if "ckpt_name" in inputs:
                    settings["model"] = inputs["ckpt_name"]
                if "unet_name" in inputs:
                    settings["unet"] = inputs["unet_name"]

            # LoRA loaders
            if "lora" in class_lower:
                if "lora_name" in inputs:
                    if "loras" not in settings:
                        settings["loras"] = []
                    settings["loras"].append({
                        "name": inputs.get("lora_name"),
                        "strength_model": inputs.get("strength_model"),
                        "strength_clip": inputs.get("strength_clip")
                    })

            # Source image
            if "loadimage" in class_lower.replace("_", ""):
                if "image" in inputs and isinstance(inputs["image"], str):
                    settings["source_image"] = inputs["image"]
                if "url" in inputs and inputs["url"]:
                    settings["source_url"] = inputs["url"]

            # VAE
            if "vae" in class_lower and "loader" in class_lower:
                if "vae_name" in inputs:
                    settings["vae"] = inputs["vae_name"]

            # Guidance
            if "guidance" in inputs and isinstance(inputs["guidance"], (int, float)):
                settings["guidance"] = inputs["guidance"]

        # Second pass: extract prompts from identified nodes
        for node_id, node_data in prompt.items():
            if "inputs" not in node_data:
                continue
            inputs = node_data["inputs"]

            text_content = None
            for field in ["prompt", "text", "text_positive", "text_negative", "positive", "negative"]:
                if field in inputs and isinstance(inputs[field], str) and len(inputs[field].strip()) > 3:
                    text_content = inputs[field]
                    break

            if text_content:
                if node_id == positive_node_id:
                    settings["positive_prompt"] = text_content
                elif node_id == negative_node_id:
                    settings["negative_prompt"] = text_content
                else:
                    class_type = node_data.get("class_type", "").lower()
                    if "negative" in class_type:
                        if "negative_prompt" not in settings:
                            settings["negative_prompt"] = text_content
                    elif "positive_prompt" not in settings:
                        settings["positive_prompt"] = text_content
                    elif "negative_prompt" not in settings:
                        settings["negative_prompt"] = text_content

        return settings if settings else None

    def _format_as_text(self, metadata):
        """Format metadata as human-readable text."""
        lines = []
        lines.append("=" * 50)
        lines.append("IMAGE METADATA")
        lines.append("=" * 50)
        lines.append("")
        lines.append(f"Image: {metadata.get('image_filename', 'N/A')}")
        lines.append(f"Timestamp: {metadata.get('timestamp', 'N/A')}")
        dims = metadata.get('dimensions', {})
        lines.append(f"Dimensions: {dims.get('width', '?')} x {dims.get('height', '?')}")
        lines.append("")

        if "settings" in metadata:
            lines.append("-" * 50)
            lines.append("GENERATION SETTINGS")
            lines.append("-" * 50)
            s = metadata["settings"]

            if "model" in s:
                lines.append(f"Model: {s['model']}")
            if "unet" in s:
                lines.append(f"UNET: {s['unet']}")
            if "vae" in s:
                lines.append(f"VAE: {s['vae']}")
            if "source_image" in s:
                lines.append(f"Source Image: {s['source_image']}")
            if "source_url" in s:
                lines.append(f"Source URL: {s['source_url']}")

            if "positive_prompt" in s:
                lines.append(f"\nPositive Prompt:\n{s['positive_prompt']}")
            if "negative_prompt" in s:
                lines.append(f"\nNegative Prompt:\n{s['negative_prompt']}")

            lines.append("")
            if "seed" in s:
                lines.append(f"Seed: {s['seed']}")
            if "steps" in s:
                lines.append(f"Steps: {s['steps']}")
            if "cfg" in s:
                lines.append(f"CFG: {s['cfg']}")
            if "guidance" in s:
                lines.append(f"Guidance: {s['guidance']}")
            if "sampler_name" in s:
                lines.append(f"Sampler: {s['sampler_name']}")
            if "scheduler" in s:
                lines.append(f"Scheduler: {s['scheduler']}")
            if "denoise" in s:
                lines.append(f"Denoise: {s['denoise']}")

            if "loras" in s:
                lines.append("\nLoRAs:")
                for lora in s["loras"]:
                    lines.append(f"  - {lora.get('name')} (model: {lora.get('strength_model')}, clip: {lora.get('strength_clip')})")
            lines.append("")

        lines.append("-" * 50)
        lines.append("END METADATA")
        lines.append("-" * 50)
        return "\n".join(lines)


NODE_CLASS_MAPPINGS = {
    "SaveImageWithMetadata": SaveImageWithMetadata
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveImageWithMetadata": "Save Image + Metadata"
}
