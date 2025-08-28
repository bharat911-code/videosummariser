import os
import uuid
import shutil
import whisper
import torch
import cv2
import moviepy
from moviepy import VideoFileClip
from PIL import Image
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector
from scenedetect.stats_manager import StatsManager
from transformers import BlipProcessor, BlipForConditionalGeneration
import re
import requests
import json
import base64
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from supabase import create_client, Client

# ----------- SUPABASE ----------
SUPABASE_URL = "https://otdyrcvptxhuyktqmtzc.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Im90ZHlyY3ZwdHhodXlrdHFtdHpjIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NTI1NzIxNjIsImV4cCI6MjA2ODE0ODE2Mn0.eVz75jImlqiNb1l4da7kSW14qHjoY3ZWfwi3yzhYD4o"
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# ----------- CONFIG ----------
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# Feature toggles - set to False to skip heavy operations
ENABLE_SCENE_EXTRACTION = True
ENABLE_IMAGE_CAPTIONING = True
ENABLE_TRANSCRIPTION = True

# ----------- EXTRACT SOCIAL MEDIA METADATA ----------
def extract_social_media_metadata(url):
    try:
        import yt_dlp
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info is None:
                return {'username': 'Unknown User', 'caption': ''}
            username = info.get('uploader', 'Unknown User')
            caption = info.get('description', '')
            if not caption:
                caption = info.get('title', '')
            caption = re.sub(r'\s+', ' ', caption).strip()
            return {
                'username': username,
                'caption': caption
            }
    except Exception as e:
        return {
            'username': 'Unknown User',
            'caption': ''
        }

# ----------- UTILITY FUNCTIONS ----------
def get_next_video_number():
    files = os.listdir(DATA_DIR)
    numbers = []
    pattern = re.compile(r"video(\d+)$")
    for f in files:
        if os.path.isdir(os.path.join(DATA_DIR, f)):
            m = pattern.match(f)
            if m:
                numbers.append(int(m.group(1)))
    return max(numbers, default=0) + 1

def summarize_with_sarvam(transcript, captions, username="", video_caption=""):
    api_url = "https://api.sarvam.ai/v1/chat/completions"
    api_key = "sk_pmb1uth2_roW5Ots1Pr5ChdNZBsN8kDDs"
    if not api_key:
        raise ValueError("SARVAMTOKEN environment variable not set.")
    scene_descriptions = ""
    for i, caption in enumerate(captions, 1):
        scene_descriptions += f"{i}. {caption}\n"
    if transcript and transcript.strip():
        prompt = f"""
You are a summarization AI for Instagram Reels. Your task is to create a summary with the following weighting:
- 75% weight on the TRANSCRIPT (spoken content)
- 25% weight on CONTEXT (caption, uploader, visual scenes)

Focus primarily on what the creator is actually saying in the transcript. Use the context information only to:
1. Clarify ambiguous terms or references
2. Provide additional context when the transcript is unclear
3. Add relevant background information that supports the transcript

Avoid inventing content not present in the transcript. Stay grounded in what is actually said.

---

**UPLOADER**: {username}  
**CAPTION**: {video_caption}  
**TRANSCRIPT (75% weight)**:  
{transcript}  
**SCENE DESCRIPTIONS (25% weight)**:  
{scene_descriptions}  

---

TASK: Create a summary that prioritizes the transcript content (75%) while using context (25%) to enhance understanding. Focus on the core message being communicated through speech. Keep it concise and accurate.
"""
    else:
        prompt = f"""
You are a summarization AI for Instagram Reels. There is no transcript available, so rely entirely on visual scenes, caption, and uploader identity to describe what the video shows.

Avoid guessing. Base your summary only on what is visible or written.

---

**UPLOADER**: {username}  
**CAPTION**: {video_caption}  
**SCENE DESCRIPTIONS**:  
{scene_descriptions}  

---

TASK: Write a short, precise summary explaining what this video likely shows or discusses. Focus on what can be observed or inferred directly. Clarify ambiguous terms based on context.
"""
    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json"
    }
    data = {
        "model": "sarvam-m",
        "messages": [
            {"role": "system", "content": "You are an expert at analyzing and summarizing social media video content."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 300
    }
    response = requests.post(api_url, headers=headers, json=data)
    response.raise_for_status()
    result = response.json()
    try:
        summary = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise ValueError("No summary returned from Sarvam API.")
    # Prepend username and caption in a natural way
    meta = f"Username and caption: {username} - {video_caption}. " if username or video_caption else ""
    return (meta + summary.strip()).strip()

GENERAL_TAGS = [
    "meme", "vlog", "tutorial", "academics", "study", "sports", "news", "comedy", "review", "travel", "fashion", "food", "dance"
]

def rule_based_tag(transcript, caption, scene_descriptions):
    text = f"{transcript} {caption} {scene_descriptions}".lower()
    if "joke" in text or "funny" in text or "meme" in text:
        return "meme"
    if "tutorial" in text or "how to" in text:
        return "tutorial"
    if "dance" in text:
        return "dance"
    if "food" in text or "recipe" in text:
        return "food"
    if "news" in text:
        return "news"
    if "sport" in text or "match" in text:
        return "sports"
    if "travel" in text or "trip" in text:
        return "travel"
    if "fashion" in text or "outfit" in text:
        return "fashion"
    if "review" in text:
        return "review"
    if "vlog" in text or "day in the life" in text:
        return "vlog"
    if "comedy" in text or "skit" in text:
        return "comedy"
    if "study" in text or "academics" in text or "exam" in text or "school" in text or "university" in text:
        return "academics"
    return None

def tag_video_with_llm_or_rule(transcript, captions, username="", video_caption=""):
    scene_descriptions = " ".join(captions)
    tag = rule_based_tag(transcript, video_caption, scene_descriptions)
    if tag:
        return tag
    allowed_tags_str = ", ".join(GENERAL_TAGS)
    prompt = f'''
You are an expert at classifying social media videos. Assign a single, most relevant tag (one word, lowercase) from this list if possible: [{allowed_tags_str}].
If none fit, you may suggest a new tag, but prefer the most general and widely applicable tag from the list rather than a very specific or niche topic.
Respond with only the tag, one word, lowercase, and nothing else.

---
UPLOADER: {username}
CAPTION: {video_caption}
TRANSCRIPT: {transcript}
SCENE DESCRIPTIONS:
{scene_descriptions}
---

TAG:
'''
    api_url = "https://api.sarvam.ai/v1/chat/completions"
    api_key = "sk_pmb1uth2_roW5Ots1Pr5ChdNZBsN8kDDs"
    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json"
    }
    data = {
        "model": "sarvam-m",
        "messages": [
            {"role": "system", "content": "You are an expert at classifying social media videos."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 20
    }
    response = requests.post(api_url, headers=headers, json=data)
    response.raise_for_status()
    result = response.json()
    try:
        tag = re.findall(r'\b[a-z]+\b', result["choices"][0]["message"]["content"].strip().lower())
        tag = tag[0] if tag else "unknown"
    except (KeyError, IndexError):
        tag = "unknown"
    return tag

# ----------- STEP 1: Download video ------------
def download_video(url, video_path):
    import yt_dlp
    ydl_opts = {'outtmpl': video_path, 'format': 'mp4'}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

# ----------- STEP 2: Extract scenes using SceneDetect ----------
def extract_scenes(video_path, output_dir):
    if not ENABLE_SCENE_EXTRACTION:
        return []

    os.makedirs(output_dir, exist_ok=True)

    stats_manager = StatsManager()
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager(stats_manager)
    scene_manager.add_detector(ContentDetector(threshold=20.0))

    # Downscale to speed up (1 = full res, 2 = half res, etc.)
    video_manager.set_downscale_factor(2)
    video_manager.start()

    scene_manager.detect_scenes(frame_source=video_manager)
    scene_list = scene_manager.get_scene_list()

    saved = []
    cap = cv2.VideoCapture(video_path)  # Open only once

    for i, (start, end) in enumerate(scene_list):
        frame_num = start.get_frames()
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if ret:
            filename = os.path.join(output_dir, f"scene_{i}.jpg")
            cv2.imwrite(filename, frame)
            saved.append(filename)

    cap.release()
    return saved

# ----------- STEP 3: Caption images using BLIP ----------
def caption_images(image_paths):
    if not ENABLE_IMAGE_CAPTIONING:
        return ["No visual analysis performed"]
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    model.eval()
    captions = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(pixel_values=inputs["pixel_values"])
        caption = processor.decode(out[0], skip_special_tokens=True)
        captions.append(caption)
    return captions

# ----------- STEP 4: Transcribe audio using Whisper ----------
def extract_audio(video_path, audio_path):
    clip = VideoFileClip(video_path)
    if clip.audio is not None:
        clip.audio.write_audiofile(audio_path)


def transcribe_audio(audio_path):
    if not ENABLE_TRANSCRIPTION:
        return ""
    model = whisper.load_model("base")
    result = model.transcribe(audio_path)
    return result["text"]

# ----------- MAIN PIPELINE ----------
def process_video(url, user_id=1):
    video_id = str(uuid.uuid4())  # Generate a valid UUID
    video_dir = os.path.join(DATA_DIR, f"video{video_id}")
    os.makedirs(video_dir, exist_ok=True)
    video_path = os.path.join(video_dir, f"video{video_id}.mp4")
    audio_path = os.path.join(video_dir, f"audio{video_id}.wav")
    frames_dir = os.path.join(video_dir, f"frames{video_id}")
    transcript_path = os.path.join(video_dir, f"transcript{video_id}.txt")
    metadata = extract_social_media_metadata(url)
    username = metadata['username']
    video_caption = metadata['caption']
    download_video(url, video_path)
    extract_audio(video_path, audio_path)
    with ThreadPoolExecutor(max_workers=2) as executor:
        transcript_future = executor.submit(transcribe_audio, audio_path)
        frame_paths_future = executor.submit(extract_scenes, video_path, frames_dir)
        transcript = transcript_future.result()
        frame_paths = frame_paths_future.result()
    if isinstance(transcript, list):
        transcript = '\n'.join(str(x) for x in transcript)
    with open(transcript_path, 'w', encoding='utf-8') as f:
        f.write(transcript)
    captions = caption_images(frame_paths)
    summary = summarize_with_sarvam(transcript, captions, username, video_caption)
    tag = tag_video_with_llm_or_rule(transcript, captions, username, video_caption)
    save_to_db(video_id, user_id, url, summary, tag)
    return {"id": video_id, "url": url, "summary": summary, "tag": tag}

def save_to_db(video_id, user_id, url, summary, tag):
    data = {
        "id": video_id,
        "user_id": user_id,
        "url": url,
        "summary": summary,
        "tag": tag
    }
    response = supabase.table("scroll").insert(data).execute()
    if hasattr(response, 'error') and response.error:
        print("Supabase insert error:", response.error)
    else:
        print(f"Saved video {video_id} to Supabase for user {user_id}")

def list_all_videos_for_user(user_id=1):
    response = supabase.table("scroll").select("*").eq("user_id", user_id).order("id").execute()
    if hasattr(response, 'error') and response.error:
        print("Supabase fetch error:", response.error)
        return []
    results = response.data
    return [
        {
            "id": row["id"],
            "url": row["url"],
            "summary": row["summary"],
            "tag": row["tag"]
        }
        for row in results
    ]