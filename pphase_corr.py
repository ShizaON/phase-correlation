import cv2
import numpy as np
import matplotlib.pyplot as plt

def find_shift(img1, img2):
    f1 = np.fft.fft2(img1.astype(np.float32))
    f2 = np.fft.fft2(img2.astype(np.float32))
    cross = f1 * np.conj(f2)
    eps = 1e-10
    cross_phase = cross / (np.abs(cross) + eps)
    result = np.fft.ifft2(cross_phase)
    result = np.abs(result)
    y_peak, x_peak = np.unravel_index(np.argmax(result), result.shape)
    h, w = img1.shape
    if y_peak > h // 2:
        shift_y = y_peak - h
    else:
        shift_y = y_peak
    if x_peak > w // 2:
        shift_x = x_peak - w
    else:
        shift_x = x_peak
    return shift_x, shift_y, result

def find_rotation_scale(img1, img2):
    h, w = img1.shape
    radius = max(h, w) // 2
    polar1 = cv2.warpPolar(img1, (radius, 360), (w//2, h//2), radius, cv2.INTER_LINEAR + cv2.WARP_POLAR_LOG)
    polar2 = cv2.warpPolar(img2, (radius, 360), (w//2, h//2), radius, cv2.INTER_LINEAR + cv2.WARP_POLAR_LOG)
    shift_x, shift_y, _ = find_shift(polar1, polar2)
    angle = shift_x
    scale = np.exp(shift_y / (radius / np.log(radius)))
    return angle, scale

try:
    img_original = cv2.imread('image.jpg', 0)
    if img_original is None:
        raise Exception("Файл не найден")
except:
    print("Файл image.jpg не найден. Создаю искусственную картинку.")
    img_original = np.zeros((500, 500), dtype=np.uint8)
    for i in range(0, 500, 50):
        for j in range(0, 500, 50):
            if (i // 50 + j // 50) % 2 == 0:
                img_original[i:i+50, j:j+50] = 255

shift_x_true = 30
shift_y_true = -15
M_shift = np.float32([[1, 0, shift_x_true], [0, 1, shift_y_true]])
img_shifted = cv2.warpAffine(img_original, M_shift, (img_original.shape[1], img_original.shape[0]))

found_x, found_y, corr_map = find_shift(img_original, img_shifted)

print("="*40)
print("РЕЗУЛЬТАТЫ ПО СДВИГУ:")
print(f"Реальный сдвиг: X={shift_x_true}, Y={shift_y_true}")
print(f"Найденный сдвиг: X={found_x}, Y={found_y}")
print(f"Погрешность: X={abs(found_x - shift_x_true)}, Y={abs(found_y - shift_y_true)}")
print("="*40)

angle_true = 15
scale_true = 1.2
center = (img_original.shape[1] // 2, img_original.shape[0] // 2)
M_rot = cv2.getRotationMatrix2D(center, angle_true, scale_true)
img_transformed = cv2.warpAffine(img_original, M_rot, (img_original.shape[1], img_original.shape[0]))

found_angle, found_scale = find_rotation_scale(img_original, img_transformed)

print("РЕЗУЛЬТАТЫ ПО ПОВОРОТУ И МАСШТАБУ:")
print(f"Реальный угол: {angle_true}°, Найденный: {found_angle:.2f}°")
print(f"Реальный масштаб: {scale_true}, Найденный: {found_scale:.3f}")
print("="*40)

plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.imshow(img_original, cmap='gray')
plt.title('Оригинал')
plt.subplot(1, 3, 2)
plt.imshow(img_shifted, cmap='gray')
plt.title(f'Сдвиг X={shift_x_true}, Y={shift_y_true}')
plt.subplot(1, 3, 3)
plt.imshow(corr_map, cmap='hot')
plt.title(f'Пик сдвига: X={found_x}, Y={found_y}')
plt.show()