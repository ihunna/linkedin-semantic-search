import pandas as pd
import zipfile
import os
import tempfile
from typing import List, Dict, Any


def _read_csv_with_fallback(filepath: str) -> pd.DataFrame:
    """
    Read CSV with multiple delimiter fallbacks to handle different LinkedIn export formats.
    Tries comma, semicolon, tab, pipe, and colon separators in order.
    """
    separators = [',', ';', '\t', '|', ':']
    for sep in separators:
        try:
            df = pd.read_csv(filepath, sep=sep, engine='python')
            # Check if parsing succeeded by verifying we have multiple columns if data looks tabular
            if len(df.columns) > 1 or (len(df) > 0 and len(df.columns) >= 1):
                return df
        except Exception:
            continue
    # Final fallback with auto-detection
    try:
        return pd.read_csv(filepath, engine='python', sep=None)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV file {filepath}: {e}")


def parse_linkedin_zip(zip_path: str) -> List[Dict[str, Any]]:
    """
    Parses LinkedIn export ZIP and dynamically processes ALL CSV files found.
    Creates comprehensive profile with content from every data source.
    """
    profiles = {}  # dict keyed by profile_url or name for merging
    main_profile_key = None

    # Create temp directory for extraction
    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)

        def extract_text_from_csv(filepath: str) -> str:
            """Extract all meaningful text content from a CSV file."""
            try:
                df = _read_csv_with_fallback(filepath)
                if df.empty:
                    return ""

                # Extract text from all columns
                text_content = []
                for _, row in df.iterrows():
                    row_texts = []
                    for col in df.columns:
                        val = row.get(col, '')
                        if pd.notna(val) and str(val).strip():
                            row_texts.append(str(val).strip())
                    if row_texts:
                        text_content.append(' | '.join(row_texts))

                return '\n'.join(text_content[:20])  # Limit rows per file to avoid excessive length
            except Exception:
                return ""

        def process_csv_file(csv_path: str):
            """Process a single CSV file and add its content to the profile."""
            nonlocal main_profile_key

            filename = os.path.basename(csv_path)
            relative_path = os.path.relpath(csv_path, temp_dir)

            # Special handling for main profile files
            if filename == 'Profile.csv':
                df_profile = _read_csv_with_fallback(csv_path)
                for _, row in df_profile.iterrows():
                    first_name = row.get('First Name', '')
                    last_name = row.get('Last Name', '')
                    full_name = f"{first_name} {last_name}".strip()
                    profile_id = full_name if full_name else 'unknown'

                    profiles[profile_id] = {
                        'name': full_name,
                        'headline': row.get('Headline', ''),
                        'location': row.get('Geo Location') or row.get('Location') or '',
                        'experience': [],
                        'skills': [],
                        'additional_content': {}
                    }
                    main_profile_key = profile_id
                    break

            elif filename == 'Positions.csv' and main_profile_key:
                df_pos = _read_csv_with_fallback(csv_path)
                for _, row in df_pos.iterrows():
                    exp = {
                        'company': row.get('Company Name', ''),
                        'title': row.get('Title', ''),
                        'start_date': row.get('Started On', ''),
                        'end_date': row.get('Finished On', ''),
                        'description': row.get('Description', '')
                    }
                    profiles[main_profile_key]['experience'].append(exp)

            elif filename == 'Skills.csv' and main_profile_key:
                df_skills = _read_csv_with_fallback(csv_path)
                for _, row in df_skills.iterrows():
                    skill = row.get('Name', '')
                    if pd.notna(skill) and skill.strip():
                        profiles[main_profile_key]['skills'].append(skill.strip())

            elif filename == 'Connections.csv':
                df_conn = _read_csv_with_fallback(csv_path)
                for _, row in df_conn.iterrows():
                    first_name = row.get('First Name', '')
                    last_name = row.get('Last Name', '')
                    name = f"{first_name} {last_name}".strip()
                    if name and name not in profiles:
                        position = row.get('Position', '')
                        company = row.get('Company', '')
                        profiles[name] = {
                            'name': name,
                            'headline': position or '',
                            'location': row.get('Location', ''),
                            'experience': [{'company': company, 'title': position, 'start_date': '', 'end_date': '', 'description': ''}],
                            'skills': [],
                            'additional_content': {}
                        }

            # For all other CSV files, extract text content and add to main profile
            else:
                text_content = extract_text_from_csv(csv_path)
                if text_content and main_profile_key:
                    file_key = relative_path.replace('.csv', '').replace('/', '_').lower()
                    profiles[main_profile_key]['additional_content'][file_key] = text_content

        # First, explicitly process Profile.csv to establish main profile
        profile_csv_path = None
        for root, dirs, files in os.walk(temp_dir):
            for file in files:
                if file == 'Profile.csv':
                    profile_csv_path = os.path.join(root, file)
                    break
            if profile_csv_path:
                break

        if profile_csv_path:
            process_csv_file(profile_csv_path)

        # Then process all other CSV files (including subdirectories)
        for root, dirs, files in os.walk(temp_dir):
            for file in files:
                if file.endswith('.csv') and file != 'Profile.csv':  # Skip Profile.csv since already processed
                    csv_path = os.path.join(root, file)
                    process_csv_file(csv_path)

    # Normalize and create text blocks
    normalized_profiles = []
    for profile_id, profile in profiles.items():
        # Create text block
        experience_text = "\n".join([
            f"{exp['title']} at {exp['company']} {exp.get('start_date', '')} - {exp.get('end_date', '')}: {exp.get('description', '')}".strip()
            for exp in profile['experience'] if exp.get('title')
        ])
        skills_text = ', '.join(profile['skills'])
        text_block = f"{profile['headline']} {experience_text} Skills: {skills_text}".strip()

        # Add all additional content from every processed CSV file
        additional_content = profile.get('additional_content', {})
        for content_key, content_text in additional_content.items():
            if content_text.strip():
                text_block += f" | {content_key}: {content_text}"

        # Legacy support for specific content fields
        learning_content = profile.get('learning_content', '')
        company_interests = profile.get('company_interests', '')
        if learning_content:
            text_block += f" | Learning: {learning_content}"
        if company_interests:
            text_block += f" | Company Interests: {company_interests}"

        # Limit text length to avoid token limits (keep first ~8000 characters)
        text_block = text_block[:8000]

        normalized_profile = {
            'id': profile_id,
            'name': profile['name'],
            'headline': profile['headline'],
            'location': profile['location'],
            'experience': profile['experience'],
            'skills': profile['skills'],
            'text_for_embedding': text_block
        }
        normalized_profiles.append(normalized_profile)

    return normalized_profiles
