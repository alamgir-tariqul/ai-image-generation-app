
import os
import base64

from flask import Flask, request, jsonify
from flask_cors import CORS
from openai import OpenAI

IMAGE_MODEL = "gpt-image-2.6-sunburst"

app = Flask(__name__)
CORS(app)

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY")
)

ALLOWED_SIZES = {
    "1024x1024",
    "1536x1024",
    "1024x1536"
}


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "ok"})


@app.route("/generate", methods=["POST"])
def generate_image():
    try:
        data = request.get_json(silent=True) or {}

        prompt = data.get("prompt", "").strip()
        size = data.get("size", "1024x1024")

        if not prompt:
            return jsonify({"error": "Please enter an image prompt."}), 400

        if size not in ALLOWED_SIZES:
            size = "1024x1024"

        if not os.environ.get("OPENAI_API_KEY"):
            return jsonify({"error": "OpenAI API key is not configured."}), 500

        response = client.images.generate(
            model=IMAGE_MODEL,
            prompt=prompt,
            size=size
        )

        image_base64 = response.data[0].b64_json

        if not image_base64:
            return jsonify({"error": "Image generation returned no image."}), 500

        image_data = f"data:image/png;base64,{image_base64}"

        return jsonify({"image": image_data}), 200

    except Exception:
        app.logger.exception("Image generation failed")
        return jsonify({
            "error": "Something went wrong while generating your image. Please try again."
        }), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
