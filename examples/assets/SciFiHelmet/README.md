# SciFi Helmet

`SciFiHelmet.glb` is the **SciFi Helmet** model from the Khronos Group
[glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/SciFiHelmet).

* Model: **Michael Pavlovich**
* Conversion to glTF: **Norbert Nopper**
* License: [Creative Commons Zero v1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)
  (CC0-1.0, public domain dedication)

CC0 doesn't require attribution; we credit the authors anyway, thank you!

## Modifications

The file was repackaged by [`convert.py`](convert.py) to keep this repository small:

* textures resized from 2048×2048 to 1024×1024 and stored as JPEG (no chroma subsampling),
* ambient occlusion packed with metallic/roughness into a single "ORM" texture
  (R: occlusion, G: roughness, B: metallic),
* the mesh, unchanged, and the textures packed into one binary glTF file.

The modified file is distributed under the same CC0-1.0 terms.
