"""
Lease Clause Classifier - Classify clauses from PDF files.
Extracts field values using OpenAI after classification.
Outputs results in JSON format.
"""

import os
import sys
import json
import argparse
from pathlib import Path

from lease_classifier import LeaseClauseClassifier, PDFReader, DataLoader

# Default config file path
DEFAULT_CONFIG_FILE = "config.json"


def load_config(config_file=None):
    """
    Load configuration from JSON file.

    Args:
        config_file: Path to config file (default: config.json)

    Returns:
        Dictionary with configuration values
    """
    config_path = Path(config_file or DEFAULT_CONFIG_FILE)

    # Default configuration
    default_config = {
        "model": {
            "path": "lease_model.joblib",
            "train_data": "test_data",
            "mapping": "data_mapping/data_mapping.json",
            "fields": "data_mapping/data_mapping_fields.json"
        },
        "pdf": {
            "min_length": 30
        },
        "openai": {
            "provider": "azure",
            "api_key": "",
            "gpt_model": "gpt-4.1"
        },
        "azure": {
            "endpoint": "",
            "api_version": "2024-02-15-preview",
            "models": {
                "gpt-4.1": {
                    "deployment": "",
                    "description": "GPT-4.1 model"
                },
                "gpt-5": {
                    "deployment": "",
                    "description": "GPT-5 model"
                }
            }
        },
        "mongodb": {
            "uri": "",
            "database": "",
            "collection": "cube_outputs"
        }
    }

    if config_path.exists():
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                file_config = json.load(f)
            # Merge file config with defaults
            for section in default_config:
                if section in file_config:
                    default_config[section].update(file_config[section])
            return default_config
        except Exception:
            pass

    return default_config


def load_reverse_mapping(mapping_file):
    """Load name-to-ID mapping from data_mapping.json."""
    name_to_id = {}
    try:
        with open(mapping_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for item in data:
            if isinstance(item.get('_id'), dict):
                clause_id = item['_id'].get('$oid', '')
            else:
                clause_id = str(item.get('_id', ''))
            name = item.get('name', '')
            if clause_id and name:
                name_to_id[name] = clause_id
    except Exception:
        pass
    return name_to_id


def load_fields_mapping(fields_file):
    """Load fields mapping from data_mapping_fields.json."""
    fields = []
    try:
        with open(fields_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for item in data:
            if isinstance(item.get('_id'), dict):
                field_id = item['_id'].get('$oid', '')
            else:
                field_id = str(item.get('_id', ''))
            name = item.get('name', '')
            if field_id and name:
                fields.append({"id": field_id, "name": name})
    except Exception:
        pass
    return fields


def create_openai_client(provider, api_key, azure_endpoint=None, azure_api_version=None):
    """
    Create OpenAI client based on provider.

    Args:
        provider: 'openai' or 'azure'
        api_key: API key
        azure_endpoint: Azure OpenAI endpoint (required for Azure)
        azure_api_version: Azure API version (required for Azure)

    Returns:
        OpenAI client instance
    """
    if provider == 'azure':
        from openai import AzureOpenAI
        return AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=azure_api_version or "2024-02-15-preview"
        )
    else:
        from openai import OpenAI
        return OpenAI(api_key=api_key)


def extract_fields_with_openai(clause_text, clause_type, fields, client, model):
    """
    Extract field values from clause text using OpenAI.

    Args:
        clause_text: The clause text to extract fields from.
        clause_type: The classified clause type.
        fields: List of available fields with id and name.
        client: OpenAI client instance.
        model: Model name to use.

    Returns:
        List of extracted fields with id, name, and value.
    """
    try:
        # Create field names list for the prompt
        field_names = [f["name"] for f in fields]

        prompt = f"""Analyze the following lease clause and extract relevant field values.

Clause Type: {clause_type}
Clause Text: {clause_text}

Available fields to extract:
{json.dumps(field_names, indent=2)}

Instructions:
1. Only extract fields that have clear values mentioned in the text
2. Return a JSON object where keys are field names and values are the extracted values
3. If a field value is not found in the text, do not include it
4. For monetary values, include the currency symbol if present
5. For dates, use the format as written in the text
6. Be precise and only extract explicitly stated information

Return ONLY a valid JSON object with extracted fields, no other text."""

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a legal document analyzer. Extract specific field values from lease clauses. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=500
        )

        # Parse the response
        response_text = response.choices[0].message.content.strip()

        # Try to extract JSON from response
        if response_text.startswith("```"):
            # Remove markdown code blocks
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]
            response_text = response_text.strip()

        extracted = json.loads(response_text)

        # Map extracted values to field IDs
        result = []
        field_name_to_id = {f["name"]: f["id"] for f in fields}

        for field_name, value in extracted.items():
            if field_name in field_name_to_id and value:
                result.append({
                    "field_id": field_name_to_id[field_name],
                    "field_name": field_name,
                    "value": str(value)
                })

        return result

    except Exception as e:
        return []


def save_to_mongodb(output, mongo_uri, mongo_db, mongo_collection):
    """
    Save output to MongoDB database.

    Args:
        output: Dictionary containing the classification results.
        mongo_uri: MongoDB connection URI.
        mongo_db: Database name.
        mongo_collection: Collection name.

    Returns:
        Inserted document ID or None if failed.
    """
    try:
        from pymongo import MongoClient
        from datetime import datetime, timezone

        client = MongoClient(mongo_uri)
        db = client[mongo_db]
        collection = db[mongo_collection]

        # Add timestamp to output
        output["created_at"] = datetime.now(timezone.utc)

        result = collection.insert_one(output)
        client.close()

        return str(result.inserted_id)
    except Exception as e:
        print(json.dumps({"error": f"MongoDB save failed: {str(e)}"}), file=sys.stderr)
        return None


def main():
    parser = argparse.ArgumentParser(description='Classify lease clauses from PDF and extract fields')
    parser.add_argument('pdf', type=str,
                        help='Path to PDF file containing lease clauses (required)')
    parser.add_argument('--config', type=str, default='config.json',
                        help='Path to config file (default: config.json)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON file path (default: prints to console)')
    parser.add_argument('--no-fields', action='store_true',
                        help='Skip field extraction with OpenAI')
    parser.add_argument('--gpt-model', type=str, default=None,
                        choices=['gpt-4.1', 'gpt-5'],
                        help='GPT model to use: gpt-4.1 or gpt-5 (overrides config)')
    args = parser.parse_args()

    # Load configuration from file
    config = load_config(args.config)

    # Check if PDF exists
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(json.dumps({"error": f"PDF file not found: {args.pdf}"}), file=sys.stderr)
        sys.exit(1)

    # Get settings from config
    model_file = config["model"]["path"]
    train_data = config["model"]["train_data"]
    mapping_file = config["model"]["mapping"]
    fields_file = config["model"]["fields"]
    min_length = config["pdf"]["min_length"]

    # Get OpenAI settings from config (env vars override config)
    provider = config["openai"]["provider"]
    openai_api_key = os.environ.get('OPENAI_API_KEY') or config["openai"]["api_key"]

    # Get GPT model - command line overrides config
    gpt_model = args.gpt_model or config["openai"]["gpt_model"]

    # Get Azure settings from config (env vars override config)
    azure_endpoint = os.environ.get('AZURE_OPENAI_ENDPOINT') or config["azure"]["endpoint"]
    azure_api_version = config["azure"]["api_version"]

    # Get Azure deployment name for the selected model
    azure_deployment = ""
    azure_models = config["azure"].get("models", {})
    if gpt_model in azure_models:
        azure_deployment = azure_models[gpt_model].get("deployment", "")

    # Validate Azure configuration
    if provider == 'azure' and not azure_endpoint:
        print(json.dumps({"error": "Azure endpoint required. Set in config.json or AZURE_OPENAI_ENDPOINT env var"}), file=sys.stderr)
        sys.exit(1)

    extract_fields = not args.no_fields and openai_api_key

    # Create OpenAI client if field extraction is enabled
    openai_client = None
    deployment_name = gpt_model  # Default to model name
    if extract_fields:
        openai_client = create_openai_client(
            provider=provider,
            api_key=openai_api_key,
            azure_endpoint=azure_endpoint,
            azure_api_version=azure_api_version
        )
        # For Azure, use deployment name if specified
        if provider == 'azure' and azure_deployment:
            deployment_name = azure_deployment

    # Load reverse mapping (name -> ID)
    mapping_path = Path(mapping_file)
    name_to_id = {}
    if mapping_path.exists():
        name_to_id = load_reverse_mapping(mapping_file)

    # Load fields mapping
    fields = []
    fields_path = Path(fields_file)
    if fields_path.exists() and extract_fields:
        fields = load_fields_mapping(fields_file)

    # Load or train classifier
    model_path = Path(model_file)
    if model_path.exists():
        classifier = LeaseClauseClassifier.load(model_file)
    else:
        # Load training data with mapping
        train_path = Path(train_data)

        if not train_path.exists():
            print(json.dumps({"error": f"Training data folder not found: {train_data}"}), file=sys.stderr)
            sys.exit(1)

        mapping_for_train = mapping_file if mapping_path.exists() else None
        texts, labels = DataLoader.load_with_mapping(train_data, mapping_for_train)

        if len(texts) == 0:
            print(json.dumps({"error": "No training data found"}), file=sys.stderr)
            sys.exit(1)

        classifier = LeaseClauseClassifier(
            kernel='rbf',
            C=1.0,
            max_features=5000
        )
        classifier.fit(texts, labels)
        classifier.save(model_file)

    # Extract clauses from PDF
    test_clauses = PDFReader.extract_clauses(args.pdf, min_length=min_length)

    if not test_clauses:
        full_text = PDFReader.read_pdf(args.pdf)
        test_clauses = [s.strip() for s in full_text.split('.') if len(s.strip()) > min_length]

    if not test_clauses:
        print(json.dumps({"error": "No text could be extracted from PDF"}), file=sys.stderr)
        sys.exit(1)

    # Classify each clause and build results
    clauses_results = []
    fields_results = []

    for idx, clause in enumerate(test_clauses):
        prediction = classifier.predict(clause)
        proba = classifier.predict_proba(clause)
        confidence = proba[prediction]

        # Get mapping ID for the predicted type
        type_id = name_to_id.get(prediction, None)

        clause_result = {
            "clause_index": idx,
            "text": clause,
            "type": prediction,
            "type_id": type_id,
            "confidence": round(confidence, 4)
        }
        clauses_results.append(clause_result)

        # Extract fields using OpenAI if enabled
        if extract_fields and fields and openai_client:
            extracted_fields = extract_fields_with_openai(
                clause, prediction, fields, openai_client, deployment_name
            )
            for field in extracted_fields:
                field["clause_index"] = idx
                fields_results.append(field)

    # Build output JSON
    output = {
        "pdf_file": str(pdf_path.name),
        "total_clauses": len(clauses_results),
        "total_fields": len(fields_results),
        "field_extraction_enabled": extract_fields,
        "clauses": clauses_results,
        "fields": fields_results
    }

    # Get MongoDB settings from config
    mongo_config = config.get("mongodb", {})
    mongo_uri = os.environ.get('MONGODB_URI') or mongo_config.get("uri", "")
    mongo_db = mongo_config.get("database", "")
    mongo_collection = mongo_config.get("collection", "cube_outputs")

    # Save to MongoDB if configured
    mongo_id = None
    if mongo_uri and mongo_db:
        mongo_id = save_to_mongodb(output.copy(), mongo_uri, mongo_db, mongo_collection)
        if mongo_id:
            output["_id"] = mongo_id

    # Output JSON
    json_output = json.dumps(output, indent=2, ensure_ascii=False)

    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(json_output)
        print(f"Results saved to: {args.output}")
        if mongo_id:
            print(f"Results saved to MongoDB: {mongo_id}")
    else:
        print(json_output)
        if mongo_id:
            print(f"\nSaved to MongoDB with ID: {mongo_id}", file=sys.stderr)


if __name__ == '__main__':
    main()
