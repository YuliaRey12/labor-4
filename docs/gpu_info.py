import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print("VRAM (GB):", round(props.total_memory / (1024 ** 3), 2))
else:
    print("GPU name: None")
    print("VRAM (GB): 0")