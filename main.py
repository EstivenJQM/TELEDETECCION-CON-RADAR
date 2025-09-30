import os
import numpy as np
import cv2
from scipy.ndimage import median_filter
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans

# ========= Punto 1 =========

# ---------- CONFIGURACIÓN LOCAL ----------
basepath = os.path.join(os.getcwd(), 'Vision e IA')  # Ruta relativa al proyecto
subfolders = {
    'input': '1. GRD',
    'rescale': '2. Rescale',
    'filtered': '2.1 Filtered',
    'clustered': '3. Clustered',
    'water': '4. Water'
}

# Crear carpetas si no existen
for folder in subfolders.values():
    os.makedirs(os.path.join(basepath, folder), exist_ok=True)

# ---------- CARGAR IMAGEN ----------
imgname = '1.tiff'
img_path = os.path.join(basepath, subfolders['input'], imgname)
img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

if img is None:
    raise FileNotFoundError(f'No se pudo cargar la imagen en: {img_path}')

# ---------- REESCALAR LA IMAGEN ----------

img2 = img.astype(np.single)
escala_display = np.mean(img2) * 3.0
min_val = np.min(img2)

img2[img2 > escala_display] = escala_display
img2[img2 < min_val] = 0

img3 = 255.0 * (img2 / escala_display)
img4 = img3.astype(np.uint8)

# ---------- GUARDAR IMAGEN REESCALADA ----------
rescale_path = os.path.join(basepath, subfolders['rescale'], imgname)
cv2.imwrite(rescale_path, img4)
print(f'[INFO] Imagen re-escalada guardada')

# # ---------- FILTRADO MEDIANA ----------
filtered_img = median_filter(img4, size=3)
filtered_path = os.path.join(basepath, subfolders['filtered'], imgname)

# ---------- GUARDAR IMAGEN FILTRADA ----------
cv2.imwrite(filtered_path, filtered_img)
print(f'[INFO] Imagen filtrada guardada')

# ---------- VISUALIZACIÓN (ZOOM) ----------
x, y, w, h = 6929, 2627, 700, 500 

img_path_rescale = os.path.join(basepath, subfolders['rescale'], imgname)
img_path_filtered = os.path.join(basepath, subfolders['filtered'], imgname)

original_img = cv2.imread(img_path_rescale, cv2.IMREAD_GRAYSCALE)
filtered_img = cv2.imread(img_path_filtered, cv2.IMREAD_GRAYSCALE)

#original_img = cv2.imread(rescale_path, cv2.IMREAD_GRAYSCALE)
#filtered_img = cv2.imread(filtered_path, cv2.IMREAD_GRAYSCALE)

fig, axs = plt.subplots(1, 2, figsize=(10, 5))
axs[0].imshow(original_img[y:y+h, x:x+w], cmap='gray')
axs[0].set_title('Original (re-escalada)')
axs[0].axis('off')

axs[1].imshow(filtered_img[y:y+h, x:x+w], cmap='gray')
axs[1].set_title('Filtrada')
axs[1].axis('off')

plt.tight_layout()
plt.show()

# ========= Punto 2 =========

# ---------- FUNCIÓN DE CLUSTERING ULTRA-OPTIMIZADA ----------

def apply_kmeans_clustering_fast(image, num_clusters=4, sample_rate=0.05):

    
    h, w = image.shape
    pixel_values = image.reshape((-1, 1)).astype(np.float32)
    
    # PASO 1: Submuestreo para entrenamiento
    n_samples = int(len(pixel_values) * sample_rate)
    
    indices = np.random.choice(len(pixel_values), n_samples, replace=False)
    sample_pixels = pixel_values[indices]
    
    # PASO 2: Entrenar MiniBatchKMeans
    kmeans = MiniBatchKMeans(
        n_clusters=num_clusters,
        random_state=42,
        batch_size=10000,  # Procesa 10k píxeles por iteración
        n_init=3,          # Reduce inicializaciones
        max_iter=100       # Suficiente para convergencia
    )
    kmeans.fit(sample_pixels)

    
    # PASO 3: Predicción en bloques (ahorra RAM)
    
    # Procesar en bloques de 10 millones de píxeles
    block_size = 10_000_000
    labels = np.zeros(len(pixel_values), dtype=np.uint8)
    
    for i in range(0, len(pixel_values), block_size):
        end_idx = min(i + block_size, len(pixel_values))
        labels[i:end_idx] = kmeans.predict(pixel_values[i:end_idx])
        
    # PASO 4: Rescalar a 0-255
    clustered = (255 * labels / (num_clusters - 1)).astype(np.uint8)
    
    return clustered.reshape(image.shape)


# ---------- APLICAR CLUSTERING OPTIMIZADO ----------
clustered_results = {}

for version, img_data in [('original', original_img), ('filtered', filtered_img)]:
    
    for k in [2, 3, 4]:
        
        # Aplicar clustering rápido
        clustered_img = apply_kmeans_clustering_fast(img_data, num_clusters=k, sample_rate=0.05)
        
        # Guardar en memoria
        key = f"{version}_k{k}"
        clustered_results[key] = clustered_img
        
        # Guardar en disco
        filename = f"{imgname.split('.')[0]}_{version}_k{k}.tiff"
        save_path = os.path.join(basepath, subfolders['clustered'], filename)
        cv2.imwrite(save_path, clustered_img)
        print(f' Guardada: {filename}\n')

# ---------- VISUALIZAR RESULTADOS (SIN RELEER DISCO) ----------
print('\nGenerando visualizaciones...')

fig, axs = plt.subplots(1, 3, figsize=(15, 5))
for idx, k in enumerate([2, 3, 4]):
    clustered_img = clustered_results[f'original_k{k}']
    axs[idx].imshow(clustered_img[y:y+h, x:x+w], cmap='gray')
    axs[idx].set_title(f'Original agrupada (k={k})')
    axs[idx].axis('off')
plt.tight_layout()
plt.show()

fig, axs = plt.subplots(1, 3, figsize=(15, 5))
for idx, k in enumerate([2, 3, 4]):
    clustered_img = clustered_results[f'filtered_k{k}']
    axs[idx].imshow(clustered_img[y:y+h, x:x+w], cmap='gray')
    axs[idx].set_title(f'Filtrada agrupada (k={k})')
    axs[idx].axis('off')
plt.tight_layout()
plt.show()

print('Visualizaciones completadas')

# ========= Punto 3 =========
print('\nProcesando una imagen agrupada para extraer clase agua y calcular porcentaje...\n')

def extraer_mascara_agua(clustered_img, clase_agua_valor):
    """
    Dada una imagen agrupada y el valor de clase que representa el agua,
    devuelve una máscara binaria con solo el agua en blanco.
    """
    mask = np.zeros_like(clustered_img, dtype=np.uint8)
    mask[clustered_img == clase_agua_valor] = 255
    return mask

def calcular_porcentaje_agua(mask):
    """
    Calcula el porcentaje de píxeles blancos (agua) en la máscara binaria.
    """
    return (np.sum(mask == 255) / mask.size) * 100

# ---------- CONFIGURACIÓN ----------
imgname = '1_filtered_k4.tiff'  # ======> aqui cambio la imagen
img_path = os.path.join(basepath, subfolders['clustered'], imgname)

# Leer la imagen agrupada
clustered_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
if clustered_img is None:
    raise FileNotFoundError(f'No se pudo cargar la imagen agrupada: {img_path}')
print(f'[INFO] Imagen agrupada cargada: {imgname}')

# ---------- Determinar clase de agua ----------

clase_agua_valor = 0  # Cambia a 255 si el agua es clara en vez de oscura

# Crear máscara
mask = extraer_mascara_agua(clustered_img, clase_agua_valor)

# Guardar la máscara
mask_filename = imgname.replace('.tiff', '_agua.tiff')
mask_path = os.path.join(basepath, subfolders['water'], mask_filename)
cv2.imwrite(mask_path, mask)
print(f'[INFO] Máscara de agua guardada: {mask_filename}')

# Calcular porcentaje
porcentaje = calcular_porcentaje_agua(mask)
print(f'[INFO] Porcentaje de agua en {imgname}: {porcentaje:.2f}%')

# Visualizar resultado
plt.figure(figsize=(6, 5))
plt.imshow(mask, cmap='gray')
plt.title(f'Máscara agua - {imgname} ({porcentaje:.2f}%)')
plt.axis('off')
plt.show()


