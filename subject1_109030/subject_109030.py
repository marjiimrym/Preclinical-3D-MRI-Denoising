from pathlib import Path
import nibabel as nib
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
mnc_path = here / "mch_asy_10930_lsq6.mnc"

img = nib.load(mnc_path)
print(img.shape, img.get_data_dtype())

img.orthoview()
plt.show()
