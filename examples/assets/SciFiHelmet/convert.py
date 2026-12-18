"""Repackage the Khronos "SciFiHelmet" sample model as a light GLB.

Source: https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/SciFiHelmet
(CC0 1.0). Usage: python convert.py <directory with the original glTF files>

Changes from the original:
* textures resized from 2048x2048 to 1024x1024 and stored as JPEG (4:4:4),
* ambient occlusion packed with metallic/roughness into one "ORM" texture
  (R: occlusion, G: roughness, B: metallic), as the glTF spec allows,
* everything packed in a single binary glTF (.glb) file.
"""

import io
import json
import pathlib
import struct
import sys

from PIL import Image

SIZE = 1024


def jpeg(image, quality):
    out = io.BytesIO()
    image.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS).save(
        out, "JPEG", quality=quality, subsampling=0, optimize=True
    )
    return out.getvalue()


def main(src):
    src = pathlib.Path(src)
    gltf = json.loads((src / "SciFiHelmet.gltf").read_text())
    binary = bytearray((src / "SciFiHelmet.bin").read_bytes())

    mr = Image.open(src / "SciFiHelmet_MetallicRoughness.png").convert("RGB")
    ao = Image.open(src / "SciFiHelmet_AmbientOcclusion.png").convert("RGB")
    _, rough, metal = mr.split()
    orm = Image.merge("RGB", (ao.split()[0].resize(mr.size), rough, metal))

    images = [
        jpeg(Image.open(src / "SciFiHelmet_BaseColor.png"), 92),
        jpeg(orm, 95),
        jpeg(Image.open(src / "SciFiHelmet_Normal.png"), 95),
    ]
    gltf["images"] = []
    for data in images:
        while len(binary) % 4:
            binary.append(0)
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        gltf["images"].append({"bufferView": len(gltf["bufferViews"]) - 1, "mimeType": "image/jpeg"})
        binary += data
    gltf["textures"] = [{"sampler": 0, "source": i} for i in range(3)]
    gltf["materials"][0] = {
        "name": "SciFiHelmet",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}},
        "occlusionTexture": {"index": 1},
        "normalTexture": {"index": 2},
    }
    gltf["buffers"] = [{"byteLength": len(binary)}]
    gltf["asset"]["extras"] = {
        "title": "SciFi Helmet",
        "author": "Michael Pavlovich (model), Norbert Nopper (glTF conversion)",
        "license": "CC0-1.0",
        "source": "https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/SciFiHelmet",
        "modifications": "textures resized to 1024 and JPEG-encoded, occlusion packed in ORM, packed as GLB",
    }

    json_chunk = json.dumps(gltf, separators=(",", ":")).encode()
    json_chunk += b" " * (-len(json_chunk) % 4)
    while len(binary) % 4:
        binary.append(0)
    total = 12 + 8 + len(json_chunk) + 8 + len(binary)
    out = pathlib.Path(__file__).parent / "SciFiHelmet.glb"
    with open(out, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(json_chunk), b"JSON") + json_chunk)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0") + bytes(binary))
    print(f"wrote {out} ({total / 1e6:.2f} MB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
