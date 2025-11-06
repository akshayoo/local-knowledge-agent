import requests
from bs4 import BeautifulSoup
import re

class TextExtractor:
    
    def __init__(self, url: str):
        self.url = url
        self.soup = None
        
    def fetch_page(self) -> bool:
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(self.url, headers=headers, timeout=15)
            response.raise_for_status()
            self.soup = BeautifulSoup(response.content, 'html.parser')
            return True
        except Exception as e:
            print(f"Error fetching page: {e}")
            return False
    
    def remove_unwanted_elements(self):

        unwanted_tags = ['script', 'style', 'nav', 'footer', 'header', 
                        'aside', 'iframe', 'noscript']
        
        for tag in unwanted_tags:
            for element in self.soup.find_all(tag):
                element.decompose()
        
        unwanted_patterns = ['advertisement', 'ads', 'social', 'share', 
                           'navigation', 'sidebar', 'menu', 'cookie', 
                           'popup', 'banner', 'comment']
        
        for pattern in unwanted_patterns:
            for element in self.soup.find_all(class_=re.compile(pattern, re.I)):
                element.decompose()
            for element in self.soup.find_all(id=re.compile(pattern, re.I)):
                element.decompose()
    
    def extract_text(self) -> str:

        if not self.fetch_page():
            return ""
        
        self.remove_unwanted_elements()
        
        main_content = None
        content_selectors = [
            self.soup.find('article'),
            self.soup.find('main'),
            self.soup.find('div', {'role': 'main'}),
            self.soup.find('div', class_=re.compile('article|content|main|body', re.I)),
        ]
        
        for selector in content_selectors:
            if selector:
                main_content = selector
                break
        
        if not main_content:
            main_content = self.soup.find('body')
        
        if not main_content:
            return ""
        
        text = main_content.get_text(separator='\n', strip=True)
        
        text = re.sub(r'\n\s*\n+', '\n\n', text) 
        text = re.sub(r' +', ' ', text)  
        text = text.strip()
        
        return text


if __name__ == "__main__":
    
    url = ""
    article_txt = TextExtractor(url).extract_text()
    
    print(f"Extracted {len(article_txt)} characters")
    print(f"\nFirst 500 characters:\n{article_txt[:500]}")
    
    print(f"\n\nWord count: {len(article_txt.split())}")
    