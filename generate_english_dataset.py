import pandas as pd
import random
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

# Real news templates with various topics
real_news_templates = [
    # Politics
    "The government announced new infrastructure development plans worth ${amount} billion for the fiscal year.",
    "Parliament passed legislation to strengthen data privacy laws in the country.",
    "The Prime Minister held bilateral talks with leaders from {country} to enhance trade relations.",
    "Election Commission announced dates for upcoming state elections in {region}.",
    "Supreme Court delivered a landmark judgment on {topic} affecting millions of citizens.",
    
    # Economy
    "Stock market indices closed {direction} by {percent}% amid global economic concerns.",
    "Central bank kept interest rates unchanged at {rate}% in the latest monetary policy meeting.",
    "GDP growth for the quarter came in at {percent}%, meeting economist expectations.",
    "Unemployment rate {direction} to {percent}% according to latest government statistics.",
    "Inflation rate recorded at {percent}% driven by food and fuel prices.",
    
    # Technology
    "Major tech company launched new {product} featuring advanced AI capabilities.",
    "Researchers developed breakthrough in {field} that could revolutionize the industry.",
    "Cybersecurity experts warn about new {threat} targeting online banking systems.",
    "Scientists successfully tested {technology} with promising results in clinical trials.",
    "Space agency announced plans for {mission} scheduled for next year.",
    
    # Health
    "Health authorities reported {number} new cases of {disease} in the past week.",
    "Medical research reveals link between {factor1} and {factor2} in recent study.",
    "Hospitals implement new protocols for treating {condition} patients.",
    "Vaccination campaign reaches milestone of {number} million doses administered.",
    "WHO recommends new guidelines for managing {health_issue}.",
    
    # Environment
    "Climate report shows global temperatures rose by {temp} degrees this year.",
    "Government pledges to reduce carbon emissions by {percent}% by {year}.",
    "Scientists discover {number} new species in {location} rainforest.",
    "Renewable energy capacity increased by {percent}% in the past year.",
    "Study shows ocean plastic pollution affecting marine life in {region}.",
    
    # Sports
    "National team won {medal} medal at the international {sport} championship.",
    "Star player scored {number} goals in the thrilling match against {country}.",
    "Olympic committee announced host city for {year} games will be {city}.",
    "Tennis player wins {tournament} title after defeating rival in five sets.",
    "Cricket board announces schedule for upcoming {series} series.",
    
    # Education
    "University announces new scholarship program for students from underprivileged backgrounds.",
    "Education ministry launches initiative to improve digital literacy in rural areas.",
    "Research institute publishes findings on {topic} in prestigious journal.",
    "Students secure record placements in {sector} with average salary of ${amount}.",
    "Board examination results show {percent}% pass rate across the state.",
    
    # Culture
    "Film receives critical acclaim at {festival} International Film Festival.",
    "Museum opens new exhibition showcasing {period} art and artifacts.",
    "Author wins literary award for novel exploring themes of {theme}.",
    "Music festival attracts thousands of fans with lineup featuring {genre} artists.",
    "Documentary about {topic} premieres to positive reviews.",
]

# Fake news templates (sensational, unverified)
fake_news_templates = [
    # Conspiracy theories
    "BREAKING: Secret documents reveal government hiding truth about {topic}!",
    "Scientists shocked! {Product} contains dangerous {chemical} that causes {disease}!",
    "EXPOSED: {Celebrity} caught in major scandal involving {crime}!",
    "Alien artifacts discovered in {location} - government trying to cover up!",
    "URGENT: {Product} recalled after {number} deaths - mainstream media silent!",
    
    # Medical misinformation
    "Doctors don't want you to know! {Natural_remedy} cures {disease} in {number} days!",
    "SHOCKING truth about vaccines - {Effect} found in {percent}% of children!",
    "Cancer industry hiding the cure! Simple {item} eliminates tumors!",
    "Hospital warns: {Common_item} causes {disease} - thrown away immediately!",
    "Medical breakthrough suppressed! {Item} reverses aging by {number} years!",
    
    # Political misinformation
    "{Politician} secretly planning to {action} - insider leaks shocking details!",
    "BOMBSHELL: Video proof of election fraud in {location} surfaces online!",
    "Breaking: {Country} planning attack on {location} - war imminent!",
    "{Political_party} caught paying protesters ${amount} to stage demonstrations!",
    "Leaked memo reveals plan to {action} - citizens in danger!",
    
    # Financial scams
    "This one weird trick makes you ${amount} per day from home!",
    "Billionaires panic as {crypto} rises {number}% overnight - invest now!",
    "Bank collapse imminent - withdraw all cash immediately or lose everything!",
    "{Company} stock to increase {percent}% tomorrow - secret insider tip!",
    "Government seizing bank accounts - move money to {currency} now!",
    
    # Sensational claims
    "{Celebrity} found dead in {location} - police suspect murder!",
    "World ending on {date} - scientists confirm apocalypse scenario!",
    "Miracle baby born with ability to {power} - doctors baffled!",
    "Time traveler from {year} warns about upcoming disaster in {location}!",
    "{Animal} attacks increasing by {percent}% - authorities covering up deaths!",
    
    # Technology fears
    "5G towers causing {disease} - {number} studies prove deadly connection!",
    "Your smartphone listening to everything - discovered {number} hidden apps!",
    "Facebook AI gone rogue - deleting accounts that expose {topic}!",
    "WhatsApp message going viral causes phone to {action} - delete immediately!",
    "Smart meters killing families - {number} deaths covered up by officials!",
    
    # False success stories
    "Mom discovers {item} that makes ${amount} monthly - companies hate her!",
    "Student drops out, earns ${amount} in {number} months using this trick!",
    "Unemployed man becomes millionaire overnight with {method}!",
    "Retired teacher reveals {secret} that made ${amount} in {number} days!",
    "{Age}-year-old discovers loophole that makes ${amount} daily!",
]

# Data for filling templates
filler_data = {
    "amount": ["1.5", "2", "3.5", "5", "10", "25", "50", "100", "500"],
    "country": ["China", "USA", "Germany", "France", "Japan", "UK", "Canada", "Australia"],
    "region": ["Maharashtra", "Tamil Nadu", "Karnataka", "Delhi", "Uttar Pradesh"],
    "topic": ["environmental protection", "labor rights", "education reform", "healthcare access", "digital privacy"],
    "direction": ["higher", "lower", "up", "down"],
    "percent": ["0.5", "1.2", "2.3", "3.5", "5", "7.8", "10", "15", "20", "50", "100", "200", "500"],
    "rate": ["4.5", "5.0", "5.5", "6.0", "6.5"],
    "number": ["10", "25", "50", "100", "500", "1000", "5000", "10000", "50000", "100000"],
    "product": ["smartphone", "laptop", "tablet", "smartwatch", "wireless earbuds"],
    "field": ["quantum computing", "renewable energy", "biotechnology", "artificial intelligence", "nanotechnology"],
    "threat": ["malware", "phishing attack", "ransomware", "data breach", "zero-day exploit"],
    "technology": ["vaccine", "drug", "treatment", "diagnostic tool", "medical device"],
    "mission": ["Mars exploration", "lunar landing", "satellite deployment", "space station mission"],
    "disease": ["influenza", "COVID-19", "dengue", "malaria", "tuberculosis"],
    "factor1": ["diet", "exercise", "sleep", "stress", "genetics"],
    "factor2": ["heart disease", "diabetes", "mental health", "longevity", "cancer prevention"],
    "condition": ["cardiac", "respiratory", "neurological", "infectious"],
    "health_issue": ["hypertension", "obesity", "mental health", "maternal care"],
    "temp": ["0.2", "0.5", "0.8", "1.0", "1.5"],
    "year": ["2025", "2030", "2035", "2040", "2050"],
    "location": ["Amazon", "Congo", "Borneo", "Madagascar"],
    "medal": ["gold", "silver", "bronze"],
    "sport": ["athletics", "badminton", "wrestling", "boxing", "shooting"],
    "city": ["Paris", "Los Angeles", "Brisbane", "Mumbai", "Tokyo"],
    "tournament": ["Wimbledon", "US Open", "French Open", "Australian Open"],
    "series": ["Test", "ODI", "T20"],
    "sector": ["technology", "finance", "consulting", "engineering"],
    "festival": ["Cannes", "Berlin", "Venice", "Toronto"],
    "period": ["Renaissance", "Mughal", "Contemporary", "Modern"],
    "theme": ["identity", "migration", "social justice", "family", "love"],
    "genre": ["rock", "classical", "jazz", "indie", "electronic"],
    "Celebrity": ["Famous Actor", "Popular Singer", "Well-known Politician", "Sports Star"],
    "crime": ["fraud", "corruption", "tax evasion", "illegal activities"],
    "chemical": ["toxic substance", "harmful additive", "banned chemical", "carcinogenic compound"],
    "Natural_remedy": ["turmeric", "ginger", "apple cider vinegar", "coconut oil", "lemon water"],
    "Common_item": ["microwave", "plastic bottle", "aluminum foil", "non-stick pan"],
    "Effect": ["brain damage", "autism", "infertility", "chronic illness"],
    "item": ["baking soda", "vitamin C", "garlic", "green tea", "honey"],
    "Politician": ["Opposition Leader", "Prime Minister", "President", "Governor"],
    "action": ["impose martial law", "ban elections", "seize property", "restrict freedom"],
    "Political_party": ["Opposition party", "Ruling party", "Regional party"],
    "crypto": ["Bitcoin", "Ethereum", "Dogecoin", "new cryptocurrency"],
    "Company": ["Tech giant", "Major bank", "Fortune 500 company"],
    "currency": ["gold", "cryptocurrency", "foreign currency"],
    "power": ["predict future", "heal others", "read minds", "fly"],
    "date": ["December 2026", "January 2027", "June 2027"],
    "Animal": ["Dog", "Snake", "Spider", "Bear"],
    "Age": ["25", "30", "40", "45", "50", "60"],
    "method": ["cryptocurrency trading", "stock market tricks", "online business"],
    "secret": ["investment strategy", "trading method", "business model"],
}

def fill_template(template):
    """Fill template with random data from filler_data"""
    text = template
    for key, values in filler_data.items():
        placeholder = "{" + key + "}"
        if placeholder in text:
            text = text.replace(placeholder, random.choice(values))
    return text

def generate_dataset(num_samples=30000):
    """Generate fake news dataset with balanced classes"""
    data = []
    
    # Generate half real news and half fake news
    num_per_class = num_samples // 2
    
    print(f"Generating {num_per_class} real news samples...")
    for i in range(num_per_class):
        template = random.choice(real_news_templates)
        text = fill_template(template)
        data.append({
            'text': text,
            'label': 0,  # 0 for real news
            'language': 'english'
        })
        if (i + 1) % 5000 == 0:
            print(f"Generated {i + 1} real news samples")
    
    print(f"Generating {num_per_class} fake news samples...")
    for i in range(num_per_class):
        template = random.choice(fake_news_templates)
        text = fill_template(template)
        data.append({
            'text': text,
            'label': 1,  # 1 for fake news
            'language': 'english'
        })
        if (i + 1) % 5000 == 0:
            print(f"Generated {i + 1} fake news samples")
    
    # Create DataFrame and shuffle
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    print("Starting English dataset generation...")
    print("="*60)
    
    # Generate 30,000 samples
    df = generate_dataset(num_samples=30000)
    
    # Save to CSV
    output_file = "english_fake_news_dataset.csv"
    df.to_csv(output_file, index=False, encoding='utf-8')
    
    print("="*60)
    print(f"Dataset generation complete!")
    print(f"Total samples: {len(df)}")
    print(f"Real news: {len(df[df['label']==0])}")
    print(f"Fake news: {len(df[df['label']==1])}")
    print(f"Saved to: {output_file}")
    print("\nSample data:")
    print(df.head(10))
