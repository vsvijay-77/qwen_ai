import os
import time
import uuid
import tempfile
import torch

from threading import Thread

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image

from qwen_vl_utils import process_vision_info

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    TextIteratorStreamer,
)


# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"

TEXT_MAX_TOKENS = 150
IMAGE_MAX_TOKENS = 120
PLAN_MAX_TOKENS = 250

MAX_IMAGE_SIZE = 240

MAX_FILE_SIZE = 5 * 1024 * 1024


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():

    device = "cuda"
    dtype = torch.bfloat16

    print("Using NVIDIA CUDA")
    print("GPU:", torch.cuda.get_device_name(0))

elif torch.backends.mps.is_available():

    device = "mps"
    dtype = torch.float16

    print("Using Apple MPS")

else:

    device = "cpu"
    dtype = torch.float32

    print("Using CPU")


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("Loading model...")
print("Model:", MODEL_NAME)
print("Device:", device)
print("Dtype:", dtype)
print("=" * 60)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    dtype=dtype,
)

model = model.to(device)

model.eval()

processor = AutoProcessor.from_pretrained(
    MODEL_NAME
)

print("Model loaded!")
print("=" * 60)


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Qwen2.5-VL AI API",
    description="Text, Image and Planning AI API",
    version="1.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# FRONTEND
# ============================================================

@app.get("/")
async def frontend():

    return {"WORKING SUCCESSFULLY"}


# ============================================================
# STATUS
# ============================================================

@app.get("/status")
async def status():

    if torch.cuda.is_available():

        gpu = torch.cuda.get_device_name(0)

    elif torch.backends.mps.is_available():

        gpu = "Apple Silicon GPU"

    else:

        gpu = "CPU"

    return {
        "status": "online",
        "model": MODEL_NAME,
        "device": device,
        "gpu": gpu,
        "workers": 1,
        "endpoints": [
            "/text",
            "/image",
            "/plan",
        ],
        "streaming": True,
    }


# ============================================================
# IMAGE OPTIMIZATION
# ============================================================

def optimize_image(
    input_path: str,
    output_path: str,
):

    start = time.time()

    image = Image.open(input_path)

    if image.mode != "RGB":

        image = image.convert("RGB")

    original_size = image.size

    image.thumbnail(
        (
            MAX_IMAGE_SIZE,
            MAX_IMAGE_SIZE,
        ),
        Image.Resampling.LANCZOS,
    )

    image.save(
        output_path,
        format="JPEG",
        quality=85,
        optimize=True,
    )

    print(
        "Image:",
        original_size,
        "->",
        image.size,
    )

    print(
        f"Image optimization: "
        f"{time.time() - start:.2f}s"
    )


# ============================================================
# GENERATE STREAM
# ============================================================

def generate_stream(
    user_prompt: str,
    system_prompt: str | None,
    max_new_tokens: int,
    image_path: str | None = None,
):

    total_start = time.time()

    # ========================================================
    # DEFAULT SYSTEM PROMPT
    # ========================================================

    if system_prompt is None or not system_prompt.strip():

        system_prompt = (
            "You are a helpful AI assistant."
        )


    # ========================================================
    # BUILD MESSAGES
    # ========================================================

    if image_path:

        messages = [

            {
                "role": "system",
                "content": system_prompt,
            },

            {
                "role": "user",
                "content": [

                    {
                        "type": "image",
                        "image": (
                            f"file://"
                            f"{os.path.abspath(image_path)}"
                        ),
                    },

                    {
                        "type": "text",
                        "text": user_prompt,
                    },

                ],
            },

        ]

    else:

        messages = [

            {
                "role": "system",
                "content": system_prompt,
            },

            {
                "role": "user",
                "content": user_prompt,
            },

        ]


    # ========================================================
    # LOG
    # ========================================================

    print()
    print("=" * 60)

    print("NEW REQUEST")

    print(
        "System prompt:",
        system_prompt[:100]
    )

    print(
        "User prompt:",
        user_prompt
    )

    print(
        "Max tokens:",
        max_new_tokens
    )


    # ========================================================
    # CHAT TEMPLATE
    # ========================================================

    preprocess_start = time.time()

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


    # ========================================================
    # VISION PROCESSING
    # ========================================================

    image_inputs = None
    video_inputs = None

    if image_path:

        image_inputs, video_inputs = (
            process_vision_info(messages)
        )


    # ========================================================
    # PROCESSOR
    # ========================================================

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )


    preprocess_time = (
        time.time()
        - preprocess_start
    )

    print(
        f"Preprocessing: "
        f"{preprocess_time:.2f}s"
    )


    # ========================================================
    # MOVE TO DEVICE
    # ========================================================

    inputs = {

        key: value.to(device)
        if hasattr(value, "to")
        else value

        for key, value in inputs.items()

    }


    print("Starting generation...")

    generation_start = time.time()


    # ========================================================
    # STREAMER
    # ========================================================

    streamer = TextIteratorStreamer(

        processor.tokenizer,

        skip_prompt=True,

        skip_special_tokens=True,

    )


    # ========================================================
    # GENERATION
    # ========================================================

    generation_kwargs = {

        **inputs,

        "streamer": streamer,

        "max_new_tokens": max_new_tokens,

        "do_sample": False,

        "use_cache": True,

    }


    error = []


    # ========================================================
    # BACKGROUND GENERATION
    # ========================================================

    def run_generation():

        try:

            with torch.inference_mode():

                model.generate(
                    **generation_kwargs
                )

        except Exception as e:

            print(
                "GENERATION ERROR:",
                repr(e)
            )

            error.append(e)


    thread = Thread(
        target=run_generation
    )

    thread.start()


    # ========================================================
    # STREAM RESPONSE
    # ========================================================

    first_token = True

    try:

        for chunk in streamer:

            if first_token:

                first_token = False

                first_token_time = (
                    time.time()
                    - generation_start
                )

                print(
                    f"Time to first token: "
                    f"{first_token_time:.2f}s"
                )

            yield chunk.replace(
                "*",
                ""
            )

    finally:

        thread.join()


    # ========================================================
    # ERROR
    # ========================================================

    if error:

        raise error[0]


    # ========================================================
    # TOTAL TIME
    # ========================================================

    total_time = (
        time.time()
        - total_start
    )

    print(
        f"Total request time: "
        f"{total_time:.2f}s"
    )

    print("=" * 60)


# ============================================================
# TEXT ENDPOINT
# ============================================================

@app.post("/text")
async def text(

    user_prompt: str = Form(...),

    system_prompt: str | None = Form(None),

):

    return StreamingResponse(

        generate_stream(

            user_prompt=user_prompt,

            system_prompt=system_prompt,

            max_new_tokens=TEXT_MAX_TOKENS,

        ),

        media_type="text/plain",

        headers={

            "Cache-Control": "no-cache",

            "X-Accel-Buffering": "no",

        },

    )


# ============================================================
# IMAGE ENDPOINT
# ============================================================

@app.post("/image")
async def image(

    user_prompt: str = Form(...),

    image: UploadFile = File(...),

    system_prompt: str | None = Form(None),

):

    # ========================================================
    # ALLOWED TYPES
    # ========================================================

    allowed_types = {

        "image/jpeg",

        "image/png",

        "image/webp",

    }


    if image.content_type not in allowed_types:

        return {

            "status": "error",

            "message": (
                "Only JPEG, PNG and WebP "
                "images are allowed"
            )

        }


    # ========================================================
    # READ IMAGE
    # ========================================================

    contents = await image.read()


    # ========================================================
    # FILE SIZE
    # ========================================================

    if len(contents) > MAX_FILE_SIZE:

        return {

            "status": "error",

            "message": (
                "Image too large. "
                "Maximum size is 5 MB"
            )

        }


    # ========================================================
    # TEMPORARY FILES
    # ========================================================

    original_file = tempfile.NamedTemporaryFile(
        suffix=".img",
        delete=False
    )

    original_path = original_file.name

    original_file.write(contents)

    original_file.close()


    optimized_file = tempfile.NamedTemporaryFile(
        suffix=".jpg",
        delete=False
    )

    optimized_path = optimized_file.name

    optimized_file.close()


    print(
        "Image received:",
        image.filename
    )


    # ========================================================
    # OPTIMIZE IMAGE
    # ========================================================

    try:

        optimize_image(

            original_path,

            optimized_path

        )

    except Exception as e:

        if os.path.exists(
            original_path
        ):

            os.remove(
                original_path
            )


        if os.path.exists(
            optimized_path
        ):

            os.remove(
                optimized_path
            )


        return {

            "status": "error",

            "message":
                f"Invalid image: {str(e)}"

        }


    # ========================================================
    # DELETE ORIGINAL
    # ========================================================

    if os.path.exists(

        original_path

    ):

        os.remove(

            original_path

        )


    # ========================================================
    # RESPONSE GENERATOR
    # ========================================================

    def response_generator():

        try:

            for chunk in generate_stream(

                user_prompt=user_prompt,

                system_prompt=system_prompt,

                max_new_tokens=IMAGE_MAX_TOKENS,

                image_path=optimized_path,

            ):

                yield chunk


        except Exception as e:

            print(

                "Image generation error:",

                repr(e)

            )

            yield (

                "\nError: "

                + str(e)

            )


        finally:

            if os.path.exists(

                optimized_path

            ):

                try:

                    os.remove(

                        optimized_path

                    )

                except Exception:

                    pass


    # ========================================================
    # STREAM RESPONSE
    # ========================================================

    return StreamingResponse(

        response_generator(),

        media_type="text/plain",

        headers={

            "Cache-Control": "no-cache",

            "X-Accel-Buffering": "no-cache",

        },

    )


# ============================================================
# PLAN ENDPOINT
# ============================================================

@app.post("/plan")
async def plan(

    user_prompt: str = Form(...),

    system_prompt: str | None = Form(None),

):

    return StreamingResponse(

        generate_stream(

            user_prompt=user_prompt,

            system_prompt=system_prompt,

            max_new_tokens=PLAN_MAX_TOKENS,

        ),

        media_type="text/plain",

        headers={

            "Cache-Control": "no-cache",

            "X-Accel-Buffering": "no-cache",

        },

    )


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        "model:app",

        host="0.0.0.0",

        port=8000,

        reload=False,

        workers=1,

    )
