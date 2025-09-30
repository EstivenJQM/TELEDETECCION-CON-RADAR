#=========== 1 ===========

import os
import numpy as np
import imutils
import cv2

def align_image(image, template, maxFeatures=500, keepPercent=0.2, debug=False):
    imageGray = image.copy()
    templateGray = template.copy()

    orb = cv2.ORB_create(maxFeatures)
    (kpsA, descsA) = orb.detectAndCompute(imageGray, None)
    (kpsB, descsB) = orb.detectAndCompute(templateGray, None)

    method = cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING
    matcher = cv2.DescriptorMatcher_create(method)
    matches = matcher.match(descsA, descsB, None)
    matches = sorted(matches, key=lambda x: x.distance)
    keep = int(len(matches) * keepPercent)
    matches = matches[:keep]

    if debug:
        matchedVis = cv2.drawMatches(image, kpsA, template, kpsB, matches, None)
        matchedVis = imutils.resize(matchedVis, width=1000)
        cv2.imshow("Matched Keypoints", matchedVis)
        cv2.waitKey(0)

    ptsA = np.zeros((len(matches), 2), dtype="float")
    ptsB = np.zeros((len(matches), 2), dtype="float")
    for (i, m) in enumerate(matches):
        ptsA[i] = kpsA[m.queryIdx].pt
        ptsB[i] = kpsB[m.trainIdx].pt

    (H, mask) = cv2.findHomography(ptsA, ptsB, method=cv2.RANSAC)
    (h, w) = template.shape[:2]
    aligned = cv2.warpPerspective(image, H, (w, h))

    return aligned

# --- CONFIGURACIÓN ---
basepath = os.path.join(os.getcwd(), 'Vision e IA')
subfolders = {
    'rescale': '2. Rescale',
    'registered': '5. Registered',
    'groundTruth': '6. GroundTruth',
    'clipped': '7. Clipped'
}

# Imagen a registrar (cambiar nombre aquí)
imgname = '5.tiff' #=====> aqui cambio la imagen
imgpath = os.path.join(basepath, subfolders['rescale'], imgname)

# Imagen de referencia
imgtemplatepath = '1.tiff'
templatepath = os.path.join(basepath, subfolders['rescale'], imgtemplatepath)
template = cv2.imread(templatepath, cv2.IMREAD_GRAYSCALE)

print("[INFO] loading image to be aligned...")
image = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
image = cv2.resize(image, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_AREA)

# --- REGISTRO ---
print("[INFO] aligning images...")
aligned = align_image(image, template, maxFeatures=500, debug=False)
aligned = cv2.resize(aligned, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_AREA)

print('Shape before alignment:', image.shape)
print('Shape after alignment:', aligned.shape)

# --- GUARDAR ---
filename_registered = os.path.splitext(os.path.basename(imgname))[0] + '_registered.tiff'
imgpathregist = os.path.join(basepath, subfolders['registered'], filename_registered)
cv2.imwrite(imgpathregist, aligned)

# --- EVALUAR MSE ---
def calculate_mse(img1, img2):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    return mse

print('MSE Before Registration:', calculate_mse(template, image))
print('MSE After Registration:', calculate_mse(template, aligned))


#=========== 2 ===========

import os
import cv2
import numpy as np

# === CONFIGURACIÓN ===
basepath = os.path.join(os.getcwd(), 'Vision e IA')
subfolders = {
    'registered': '5. Registered',
    'groundTruth': '6. GroundTruth'
}

registered_dir = os.path.join(basepath, subfolders['registered'])
output_path = os.path.join(basepath, subfolders['groundTruth'], 'AverageGT.tiff')

# === LISTAR ARCHIVOS DE LA CARPETA ===
filelist = sorted([
    os.path.join(registered_dir, f)
    for f in os.listdir(registered_dir)
    if f.endswith('.tiff') and '_registered' in f
])

print("[INFO] Se encontraron {} imágenes registradas.".format(len(filelist)))

# === LEER PRIMERA IMAGEN PARA OBTENER DIMENSIONES ===
img = cv2.imread(filelist[0], cv2.IMREAD_GRAYSCALE)
height, width = img.shape
imgacum = np.zeros((height, width), dtype=np.float32)

# === SUMAR TODAS LAS IMÁGENES ===
for imgpath in filelist:
    print(f"[INFO] Procesando {os.path.basename(imgpath)}")
    img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    imgacum += img

# === CALCULAR PROMEDIO ===
avgGT = imgacum / len(filelist)
avgGT = np.clip(avgGT, 0, 255).astype(np.uint8)

# === GUARDAR IMAGEN PROMEDIO ===
os.makedirs(os.path.dirname(output_path), exist_ok=True)
cv2.imwrite(output_path, avgGT)

print(f"[INFO] Imagen promedio guardada en: {output_path}")

#=========== 3 ===========

import os
import cv2
import numpy as np

# === CONFIGURACIÓN DE RUTAS ===
basepath = os.path.join(os.getcwd(), 'Vision e IA')
subfolders = {
    'rescale': '2. Rescale',
    'groundTruth': '6. GroundTruth',
    'clipped_noisy': os.path.join('7. Clipped', 'Noisy'),
    'clipped_gt': os.path.join('7. Clipped', 'Gtruth')
}

# Imagen no filtrada (para noisy)
noisypath = os.path.join(basepath, subfolders['rescale'], '1.tiff')

# Ground truth (imagen promedio)
gtpath = os.path.join(basepath, subfolders['groundTruth'], 'AverageGT.tiff')

# === CARGAR IMÁGENES ===
imgnoisy = cv2.imread(noisypath, cv2.IMREAD_GRAYSCALE)
imgGT = cv2.imread(gtpath, cv2.IMREAD_GRAYSCALE)

if imgnoisy is None or imgGT is None:
    raise FileNotFoundError("No se pudo cargar una de las imágenes. Verifica las rutas.")

# === PARÁMETROS ===
height, width = imgnoisy.shape
size = 512
counter = 0

# === CREAR DIRECTORIOS DE SALIDA ===
noisy_dir = os.path.join(basepath, subfolders['clipped_noisy'])
gt_dir = os.path.join(basepath, subfolders['clipped_gt'])
os.makedirs(noisy_dir, exist_ok=True)
os.makedirs(gt_dir, exist_ok=True)

# === RECORTAR Y GUARDAR PATCHES ===
for i in range(0, height - size + 1, size):
    for j in range(0, width - size + 1, size):
        # Noisy
        name_noisy = os.path.join(noisy_dir, f'{i}_{j}.tiff')
        imgcrop_noisy = imgnoisy[i:i+size, j:j+size]
        cv2.imwrite(name_noisy, imgcrop_noisy)

        # Ground Truth
        name_gt = os.path.join(gt_dir, f'{i}_{j}.tiff')
        imgcrop_GT = imgGT[i:i+size, j:j+size]
        cv2.imwrite(name_gt, imgcrop_GT)

        counter += 1
        print(f'[INFO] Parche {counter}: ({i},{j})')

print(f'[INFO] Total de parches generados: {counter}')