import torch

print("=== Проверка PyTorch + ROCm ===")
print("Версия PyTorch:", torch.__version__)
print("Доступен ли GPU (ROCm):", torch.cuda.is_available())

if torch.cuda.is_available():
    print("Количество GPU:", torch.cuda.device_count())
    print("Название вашей карты AMD:", torch.cuda.get_device_name(0))

    # Небольшой вычислительный тест на GPU
    x = torch.rand(3, 3).cuda()
    y = torch.rand(3, 3).cuda()
    z = x @ y
    print("\n[Успех] Тестовый тензор успешно создан и перемножен на GPU AMD!")
else:
    print("\n[Ошибка] PyTorch не видит вашу видеокарту AMD. Проверьте драйвер.")


#pip install --no-cache-dir https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl
