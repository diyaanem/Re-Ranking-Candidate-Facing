import turbopuffer
import voyageai
import requests
import json
import re
from typing import List, Dict, Any

# API Keys
TURBOPUFFER_API_KEY = "tpuf_wTbagsVtzNmVfzDm48lNeszzJdTaCOUF"
VOYAGE_API_KEY = "pa-vNEmoJfc5evP_SSvpxIAj3uFzs9dfppEZkpx-3kOFZy"
YOUR_EMAIL = "diya.anem@gmail.com"

# Initialize clients
tpuf = turbopuffer.Turbopuffer(
    api_key=TURBOPUFFER_API_KEY,
    region="aws-us-west-2",
)
ns = tpuf.namespace("search-test-v4")
voyage_client = voyageai.Client(api_key=VOYAGE_API_KEY)

# Query configurations
QUERIES = {
    "tax_lawyer.yml": {
        "description": "Seasoned attorney with a JD from a top U.S. law school and over three years of legal practice, specializing in corporate tax structuring and compliance.",
        "hard": "1. JD degree from an accredited U.S. law school\n2. 3+ years of experience practicing law",
        "soft": "1. Experience advising clients on tax implications\n2. Experience handling IRS audits\n3. Experience drafting legal opinions"
    },
    "junior_corporate_lawyer.yml": {
        "description": "Corporate lawyer with two years of experience at a top-tier international law firm, specializing in M&A support.",
        "hard": "1. 2-4 years of experience as a Corporate Lawyer\n2. Graduate of a reputed law school",
        "soft": "1. Experience supporting Corporate M&A transactions\n2. Experience drafting contracts\n3. Familiarity with international business law"
    },
    "radiology.yml": {
        "description": "Radiologist with an MD from India and several years of experience reading CT and MRI scans.",
        "hard": "1. MD degree from a medical school in the U.S. or India",
        "soft": "1. Board certification in Radiology\n2. 3+ years interpreting medical images\n3. Expertise in radiology reporting"
    },
    "doctors_md.yml": {
        "description": "U.S.-trained physician with over two years of experience as a general practitioner.",
        "hard": "1. MD degree from a top U.S. medical school\n2. 2+ years of clinical practice\n3. Experience as a GP",
        "soft": "1. Familiarity with EHR systems\n2. Comfort with telemedicine consultations"
    },
    "biology_expert.yml": {
        "description": "Biologist with a PhD from a top U.S. university, specializing in molecular biology and gene expression",
        "hard": "1. Completed undergraduate studies in U.S., U.K., or Canada\n2. PhD in Biology from a top U.S. university",
        "soft": "1. Research experience in molecular biology\n2. Publications in peer-reviewed journals\n3. Experience mentoring students"
    },
    "anthropology.yml": {
        "description": "PhD student in anthropology at a top U.S. university, focused on labor migration and cultural identity",
        "hard": "1. PhD (in progress or completed) in sociology, anthropology, or economics\n2. PhD program started within the last 3 years",
        "soft": "1. Expertise in ethnographic methods\n2. Strong academic output\n3. Experience applying anthropological theory"
    },
    "mathematics_phd.yml": {
        "description": "Mathematician with a PhD from a leading U.S, specializing in statistical inference and stochastic processes.",
        "hard": "1. Completed undergraduate studies in U.S., U.K., or Canada\n2. PhD in Mathematics or Statistics from top U.S. university",
        "soft": "1. Research expertise with publications\n2. Proficiency in mathematical modeling"
    },
    "quantitative_finance.yml": {
        "description": "MBA graduate from a top U.S. program with 3+ years in quantitative finance, including risk modeling and algorithmic trading.",
        "hard": "1. MBA from Prestigious U.S. university (M7)\n2. 3+ years in quantitative finance",
        "soft": "1. Experience in portfolio optimization\n2. Python proficiency\n3. Experience at global investment firms"
    },
    "bankers.yml": {
        "description": "Healthcare investment banker with over two years at a leading advisory firm, focused on M&A.",
        "hard": "1. MBA from a U.S. university\n2. 2+ years in investment banking or M&A advisory",
        "soft": "1. Healthcare-focused banking experience\n2. Led healthcare M&A transactions\n3. Familiarity with healthcare metrics"
    },
    "mechanical_engineers.yml": {
        "description": "Mechanical engineer with over three years in product development and structural design, using SolidWorks and ANSYS.",
        "hard": "1. Higher degree in Mechanical Engineering\n2. 3+ years in mechanical design or product development",
        "soft": "1. Experience with CAD tools\n2. End-to-end product lifecycle involvement\n3. Domain specialization in thermal systems"
    }
}

def generate_embedding(text: str) -> List[float]:
    """Generate embedding using Voyage AI"""
    response = voyage_client.embed(text, model="voyage-3")
    return response.embeddings[0]

def query_turbopuffer(embedding: List[float], top_k: int = 100) -> List[Dict]:
    """Query Turbopuffer collection"""
    result = ns.query(
        rank_by=("vector", "ANN", embedding),
        top_k=top_k,
        include_attributes=True,
    )
    
    # Convert to dict format
    candidates = []
    for idx, row in enumerate(result.rows):
        # Debug first row
        if idx == 0:
            print(f"\nDEBUG - Inspecting first row:")
            print(f"Row type: {type(row)}")
            print(f"Row ID: {row.id}")
            row_dict = row.model_dump()
            print(f"Row keys: {list(row_dict.keys())}")
            print(f"Row data sample: {str(row_dict)[:500]}...")
        
        # Use position-based scoring (results are already ranked by similarity)
        dist = 1.0 - (idx / top_k)
        
        # Try to get attributes multiple ways
        row_dict = row.model_dump()
        attrs = row_dict.get('attributes', {})
        
        # If still empty, print warning for first row
        if idx == 0 and not attrs:
            print(f"WARNING: No attributes found. Full row_dict keys: {row_dict.keys()}")
            print(f"Full row_dict: {row_dict}")
        
        candidates.append({
            "id": row.id,
            "dist": dist,
            "attributes": attrs
        })
    
    return candidates

def parse_requirements(hard_criteria: str, soft_criteria: str) -> Dict:
    """Extract requirements from criteria"""
    combined = f"{hard_criteria} {soft_criteria}".lower()
    
    requirements = {
        "min_years": 0,
        "required_degrees": [],
        "required_titles": []
    }
    
    # Extract years
    years_match = re.search(r'(\d+)\+?\s*years?', hard_criteria, re.IGNORECASE)
    if years_match:
        requirements["min_years"] = int(years_match.group(1))
    
    # Extract degrees
    if 'jd' in combined or 'law degree' in combined:
        requirements["required_degrees"].append('jd')
    if 'md' in combined or 'medical degree' in combined:
        requirements["required_degrees"].append('md')
    if 'bachelor' in combined:
        requirements["required_degrees"].append("bachelor's")
    if 'master' in combined and 'mba' not in combined:
        requirements["required_degrees"].append("master's")
    if 'phd' in combined or 'doctorate' in combined:
        requirements["required_degrees"].append('doctorate')
    if 'mba' in combined:
        requirements["required_degrees"].append('mba')
    
    # Extract roles
    role_keywords = ['lawyer', 'attorney', 'radiologist', 'physician', 'doctor', 
                     'biologist', 'anthropologist', 'mathematician', 'banker', 'engineer']
    for role in role_keywords:
        if role in combined:
            requirements["required_titles"].append(role)
    
    return requirements

def rerank_candidates(candidates: List[Dict], query_text: str, 
                      hard_criteria: str, soft_criteria: str) -> List[Dict]:
    """Score and re-rank candidates"""
    requirements = parse_requirements(hard_criteria, soft_criteria)
    scored_candidates = []
    
    for candidate in candidates:
        attrs = candidate.get("attributes", {})
        vector_score = candidate.get("dist", 0)
        hard_score = 0
        soft_score = 0
        
        # Hard criteria: degrees
        if requirements["required_degrees"]:
            degrees = [d.lower() for d in attrs.get("deg_degrees", [])]
            has_degree = any(
                any(req in deg for deg in degrees)
                for req in requirements["required_degrees"]
            )
            if has_degree:
                hard_score += 150
            else:
                hard_score -= 300
        
        # Hard criteria: years of experience
        experiences = attrs.get("experience", [])
        max_years = 0
        for exp in experiences:
            years_match = re.search(r'yrs_(\d+)', exp)
            if years_match:
                max_years = max(max_years, int(years_match.group(1)))
        
        if requirements["min_years"] > 0:
            if max_years >= requirements["min_years"]:
                hard_score += 100
            else:
                hard_score -= 200
        
        # Hard criteria: title match
        if requirements["required_titles"]:
            titles = [t.lower() for t in attrs.get("exp_titles", [])]
            has_title = any(
                any(role in title for title in titles)
                for role in requirements["required_titles"]
            )
            if has_title:
                hard_score += 75
        
        # Soft criteria: top schools
        schools = [s.lower() for s in attrs.get("deg_schools", [])]
        top_schools = ['harvard', 'stanford', 'mit', 'yale', 'princeton', 'oxford',
                      'cambridge', 'berkeley', 'columbia', 'chicago', 'penn', 'cornell']
        if any(any(top in school for school in schools) for top in top_schools):
            soft_score += 60
        
        # Soft criteria: prestigious companies
        companies = [c.lower() for c in attrs.get("exp_companies", [])]
        prestige = ['goldman', 'morgan', 'mckinsey', 'bain', 'bcg', 'google',
                   'deloitte', 'pwc', 'ey', 'kpmg', 'meta', 'apple', 'microsoft']
        if any(any(p in comp for comp in companies) for p in prestige):
            soft_score += 50
        
        # Soft criteria: recent grad (for PhD students)
        if 'phd student' in query_text.lower():
            end_years = attrs.get("deg_end_years", [])
            if any(y and int(y) >= 2022 for y in end_years if y):
                soft_score += 40
        
        # Calculate final score
        final_score = vector_score + (hard_score * 3) + soft_score
        
        scored_candidates.append({
            "id": candidate.get("id"),
            "name": attrs.get("name"),
            "email": attrs.get("email"),
            "final_score": final_score,
            "vector_score": vector_score,
            "hard_score": hard_score,
            "soft_score": soft_score,
            "degrees": attrs.get("deg_degrees", []),
            "titles": attrs.get("exp_titles", [])[:3],
            "companies": attrs.get("exp_companies", [])[:3]
        })
    
    return sorted(scored_candidates, key=lambda x: x["final_score"], reverse=True)

def evaluate_submission(config_path: str, object_ids: List[str], email: str) -> Dict:
    """Submit to evaluation endpoint"""
    url = "https://mercor-dev--search-eng-interview.modal.run/evaluate"
    headers = {
        "Content-Type": "application/json",
        "Authorization": email
    }
    data = {
        "config_path": config_path,
        "object_ids": object_ids
    }
    
    response = requests.post(url, headers=headers, json=data)
    response.raise_for_status()
    return response.json()

def process_query(config_name: str, query_config: Dict) -> Dict:
    """Process a single query configuration"""
    print(f"\n{'='*60}")
    print(f"Processing: {config_name}")
    print(f"{'='*60}")
    
    # Create combined query
    full_query = f"{query_config['description']}\n"
    full_query += f"Hard requirements: {query_config['hard']}\n"
    full_query += f"Preferred: {query_config['soft']}"
    
    print("Generating embedding...")
    embedding = generate_embedding(full_query)
    
    print("Querying Turbopuffer...")
    candidates = query_turbopuffer(embedding, top_k=100)
    print(f"Retrieved {len(candidates)} candidates")
    
    print("Re-ranking candidates...")
    ranked = rerank_candidates(
        candidates,
        query_config['description'],
        query_config['hard'],
        query_config['soft']
    )
    
    # Get top 10
    top_10 = ranked[:10]
    
    print("\nTop 10 Candidates:")
    for i, candidate in enumerate(top_10, 1):
        print(f"{i}. {candidate['name']} (Score: {candidate['final_score']:.2f})")
        print(f"   ID: {candidate['id']}")
        print(f"   Degrees: {', '.join(candidate['degrees'])}")
        print(f"   Scores - Vector: {candidate['vector_score']:.2f}, "
              f"Hard: {candidate['hard_score']}, Soft: {candidate['soft_score']}")
    
    # Submit for evaluation
    object_ids = [c['id'] for c in top_10]
    
    print("\nSubmitting for evaluation...")
    try:
        result = evaluate_submission(config_name, object_ids, YOUR_EMAIL)
        print(f"✅ Evaluation successful!")
        print(f"Result: {json.dumps(result, indent=2)}")
        return {"config": config_name, "result": result, "success": True}
    except Exception as e:
        print(f"❌ Evaluation failed: {str(e)}")
        return {"config": config_name, "error": str(e), "success": False}

def main():
    """Process all query configurations"""
    print("="*60)
    print("CANDIDATE RE-RANKING SYSTEM")
    print("="*60)
    print(f"\nEmail for evaluation: {YOUR_EMAIL}")
    print(f"Total configurations: {len(QUERIES)}")
    
    results = []
    
    for config_name, query_config in QUERIES.items():
        try:
            result = process_query(config_name, query_config)
            results.append(result)
        except Exception as e:
            print(f"\n❌ Error processing {config_name}: {str(e)}")
            results.append({
                "config": config_name,
                "error": str(e),
                "success": False
            })
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    successful = sum(1 for r in results if r.get("success"))
    print(f"Successful submissions: {successful}/{len(QUERIES)}")
    
    for result in results:
        status = "✅" if result.get("success") else "❌"
        print(f"{status} {result['config']}")
    
    # Save results
    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: evaluation_results.json")

if __name__ == "__main__":
    main()