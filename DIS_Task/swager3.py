from flask import Flask, request, jsonify
from flask_restx import Api, Resource, fields
from pymongo import MongoClient
import base64
import torch
from transformers import BertTokenizer, BertModel

app = Flask(__name__)

# Initialize Swagger API
api = Api(app, version="1.0", title="Skill Matcher API", description="Match resumes to job descriptions")
ns = api.namespace("skill-matcher", description="Skill Matching Operations")

# Connect to MongoDB
MONGO_URI = "mongodb://localhost:27017/"
client = MongoClient(MONGO_URI)
db = client["SkillMatcherDB"]
collection = db["match_results"]

# Define API request model
resume_model = api.model("Resume", {
    "fileName": fields.String(required=True, description="Name of the file"),
    "fileType": fields.String(required=True, description="Type of the file (e.g., pdf, docx)"),
    "data": fields.String(required=True, description="Base64-encoded resume content"),
    "candidateId": fields.Integer(required=True, description="Candidate ID"),
})

match_model = api.model("MatchRequest", {
    "resumes": fields.List(fields.Nested(resume_model), required=True, description="List of resumes with metadata")
})

# Load BERT model and tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

def parse_resume_with_bert(resume_text):
    # Tokenize and encode the text
    inputs = tokenizer(resume_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).numpy().tolist()

@ns.route("")
class SkillMatcher(Resource):
    @api.expect(match_model)
    def post(self):
        try:
            if not request.is_json:
                return jsonify({"status": "error", "message": "Invalid content type. Use application/json."}), 415

            data = request.get_json()

            if "resumes" not in data or not isinstance(data["resumes"], list):
                return jsonify({"status": "error", "message": "Invalid JSON format"}), 400

            response_resumes = []
            print("\n✅ Received Resumes:")

            for resume in data["resumes"]:
                if not all(k in resume for k in ["fileName", "fileType", "data", "candidateId"]):
                    return jsonify({"status": "error", "message": "Missing fields in resume data"}), 400

                print(f"📄 File Name: {resume['fileName']}, Type: {resume['fileType']}, Candidate ID: {resume['candidateId']}")

                try:
                    # Decode Base64 safely
                    decoded_data = base64.b64decode(resume['data'])
                    print(f"📝 Resume Data (Decoded Preview, First 50 Bytes): {decoded_data[:50]}...\n")

                    # Convert decoded bytes to string (assuming it's a text-based format like PDF or DOCX)
                    resume_text = decoded_data.decode('utf-8')

                    # Parse resume with BERT
                    parsed_resume = parse_resume_with_bert(resume_text)
                    print(f"🔍 Parsed Resume Data: {parsed_resume}")

                    # Append processed resume for response
                    response_resumes.append({
                        "fileName": resume["fileName"],
                        "fileType": resume["fileType"],
                        "candidateId": resume["candidateId"],
                        "parsedData": parsed_resume
                    })
                except Exception as e:
                    print(f"❌ Error decoding or parsing resume data: {e}")
                    return jsonify({"status": "error", "message": "Invalid resume content or encoding"}), 400

            return {"status": "success", "message": "Resumes received and parsed", "resumes": response_resumes}, 200

        except Exception as e:
            print(f"🔥 INTERNAL SERVER ERROR: {e}")
            return {"status": "error", "message": "Internal server error"}, 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
