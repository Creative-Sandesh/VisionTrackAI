import sys 
import torch 
import cv2

print("Python version:", sys.version)
print("OpenCV version:", cv2.__version__)
print("PyTorch version:", torch.__version__)

if torch.cuda.is_available():
    print("CUDA is available. GPU will be used.")
    print("GPU: ", torch.cuda.get_device_name(0))

       
    memory = torch.cuda.get_device_properties(0).total_memory
    print("VRAM: ", round(memory /( 1024 **3) , 2), "GB")

    x = torch.rand(1000, 1000, device="cuda")
    y = torch.rand(1000, 1000, device="cuda")
    result = x @ y
    torch.cuda.synchronize()
    print("GPU computation successful")
    print("Device:", result.device)
else:
    print("Cuda available : NO")
    print("Running on CPU")
