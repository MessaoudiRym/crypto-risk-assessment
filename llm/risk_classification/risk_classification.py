import google.generativeai as genai
from config.api_keys import GEMINI_API_KEY  
import json  

class LLMRiskIdentifier:
    def __init__(self):
        self.api_key = GEMINI_API_KEY
        if self.api_key:
            genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel("gemini-1.5-flash")

    def identify_risks(self, text):
        if not self.api_key:
            print("Gemini API key not configured")
            return None

        try:
            prompt = f"""You are a cryptocurrency risk assessment expert.  
            Identify potential risks in the following summary.  
            
            Categorize them into the predefined risk types:  
            
            - Market Risk  
            - Technology Risk  
            - Regulatory Risk 
            - Security Risk 
            - Project Risk 
            - Adoption & Sentiment Risk  
            
            Return a valid JSON list containing only the categories where risks are detected.
            If none apply, return an empty list: []  
            
            Summary:  
            {text}
            """ 
                
            response = self.model.generate_content(prompt)
            risk_data = response.text.strip()
            try:
                parsed = json.loads(risk_data)
                return parsed 
            except json.JSONDecodeError:
                print("[ERREUR] Réponse Gemini non JSON :", risk_data)
                return None

        except Exception as e:
            print(f"Error identifying risks: {e}")
            return None
