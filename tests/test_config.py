from src.config import AppConfig

config = AppConfig()

print("Application:", config.get("application", "name"))
print("Video:", config.video_path)
print("Frame size:", config.frame_size)
print("Confidence:", config.get("model", "confidence"))
print("Output:", config.output_dir)
print("Total zones:", len(config.zones))
