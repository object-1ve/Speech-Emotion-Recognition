import os
import shutil

SRC_DIR = r"F:\000_download\all_in\GraduationThesis\0115\Speech-Emotion-Recognition\datasets\ESD_classified"
DST_DIR = r"F:\000_download\all_in\GraduationThesis\0115\Speech-Emotion-Recognition\datasets\ESD_classified_1200"

NUM = 1200

emotions = [d for d in os.listdir(SRC_DIR) if os.path.isdir(os.path.join(SRC_DIR, d))]

for emotion in emotions:
    src_emotion_dir = os.path.join(SRC_DIR, emotion)
    dst_emotion_dir = os.path.join(DST_DIR, emotion)
    os.makedirs(dst_emotion_dir, exist_ok=True)

    files = [f for f in os.listdir(src_emotion_dir) if f.endswith(".wav")]
    files.sort()

    selected = files[:NUM]

    for f in selected:
        shutil.copy2(os.path.join(src_emotion_dir, f), os.path.join(dst_emotion_dir, f))

    print(f"{emotion}: {len(files)} -> {len(selected)} files copied")

print("Done.")
