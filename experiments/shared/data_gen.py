"""Synthetic sentence generation for RM experiments.

Generates diverse, realistic sentences across multiple domains for
codebook and retrieval evaluation. Uses template-based generation
with controlled randomness for reproducibility.
"""
import random
import numpy as np
from typing import List, Tuple, Optional

STS_CATEGORIES = [
    "technology", "science", "business", "health", "education",
    "travel", "food", "sports", "politics", "entertainment",
    "environment", "history", "art", "music", "literature",
]

_TEMPLATES = {
    "technology": [
        "The new {adj} software update improves {noun} performance by {pct}%.",
        "Engineers developed a {adj} algorithm for {noun} optimization.",
        "Cloud computing enables {adj} {noun} processing at scale.",
        "The {noun} framework supports {adj} deployment pipelines.",
        "Machine learning models achieve {adj} accuracy on {noun} tasks.",
        "A {adj} API was released for real-time {noun} analytics.",
        "The {noun} architecture uses {adj} microservices for scalability.",
        "Developers are migrating {noun} systems to {adj} infrastructure.",
        "The {adj} database engine handles {noun} queries efficiently.",
        "Open-source {noun} tools provide {adj} integration capabilities.",
    ],
    "science": [
        "Researchers discovered a {adj} mechanism in {noun} regulation.",
        "The {adj} experiment confirmed {noun} theory predictions.",
        "A {adj} study revealed new insights about {noun} dynamics.",
        "Scientists measured {adj} changes in {noun} concentration levels.",
        "The {noun} model predicts {adj} behavior under extreme conditions.",
        "Laboratory analysis showed {adj} properties in {noun} samples.",
        "The {adj} hypothesis explains {noun} formation in stellar environments.",
        "Quantum {noun} experiments demonstrate {adj} entanglement effects.",
        "The {adj} simulation accurately reproduced {noun} patterns.",
        "Genomic {noun} sequencing revealed {adj} mutations in the population.",
    ],
    "business": [
        "The company reported {adj} revenue growth in {noun} division.",
        "Market analysts predict {adj} trends in {noun} sector.",
        "The {adj} merger created opportunities in {noun} markets.",
        "Quarterly {noun} reports show {adj} profit margins.",
        "The {adj} strategy focuses on {noun} customer acquisition.",
        "Supply chain {noun} optimization achieved {adj} cost reductions.",
        "The {adj} startup raised funding for {noun} innovation.",
        "Global {noun} demand shows {adj} growth trajectory.",
        "The {adj} restructuring plan targets {noun} efficiency.",
        "Investment in {noun} technology drives {adj} competitive advantage.",
    ],
    "health": [
        "Clinical trials show {adj} results for {noun} treatment.",
        "The {adj} therapy reduces {noun} symptoms significantly.",
        "Researchers found a {adj} correlation between {noun} and lifestyle.",
        "The {noun} vaccine shows {adj} efficacy in Phase III trials.",
        "A {adj} diagnostic tool detects {noun} at early stages.",
        "The {adj} intervention program improves {noun} outcomes.",
        "Nutritional {noun} studies reveal {adj} benefits of supplements.",
        "The {adj} treatment protocol addresses {noun} complications.",
        "Mental health {noun} screening shows {adj} prevalence rates.",
        "The {adj} rehabilitation technique accelerates {noun} recovery.",
    ],
    "education": [
        "The {adj} curriculum integrates {noun} learning objectives.",
        "Students achieved {adj} scores on {noun} assessments.",
        "The {adj} teaching method improves {noun} comprehension.",
        "Online {noun} platforms offer {adj} learning experiences.",
        "The {adj} program prepares students for {noun} careers.",
        "Research indicates {adj} benefits of {noun}-based instruction.",
        "The {adj} scholarship supports {noun} research initiatives.",
        "Educational {noun} technology enables {adj} personalized learning.",
        "The {adj} mentoring framework enhances {noun} development.",
        "Assessment {noun} data reveals {adj} achievement gaps.",
    ],
    "travel": [
        "The {adj} destination offers {noun} experiences year-round.",
        "Tourists enjoy {adj} activities at {noun} attractions.",
        "The {adj} resort features {noun} accommodations and amenities.",
        "Local {noun} cuisine provides {adj} culinary adventures.",
        "The {adj} hiking trail winds through {noun} landscapes.",
        "Airlines introduced {adj} routes to {noun} destinations.",
        "The {adj} travel guide recommends {noun} excursions.",
        "Heritage {noun} sites showcase {adj} architectural styles.",
        "The {adj} cruise offers {noun} entertainment options.",
        "Eco-tourism {noun} initiatives promote {adj} sustainability.",
    ],
    "food": [
        "The {adj} recipe combines {noun} flavors harmoniously.",
        "Chefs recommend {adj} techniques for {noun} preparation.",
        "The {adj} restaurant specializes in {noun} cuisine.",
        "Organic {noun} farming produces {adj} quality ingredients.",
        "The {adj} cookbook features {noun} dishes from diverse cultures.",
        "Food critics praised the {adj} {noun} tasting menu.",
        "The {adj} fermentation process enhances {noun} flavor profiles.",
        "Seasonal {noun} menus highlight {adj} local produce.",
        "The {adj} baking technique creates {noun} textures.",
        "Plant-based {noun} alternatives offer {adj} nutritional value.",
    ],
    "sports": [
        "The {adj} athlete broke the {noun} record this season.",
        "Coaches implemented {adj} strategies for {noun} matches.",
        "The {adj} training regimen focuses on {noun} performance.",
        "Fans celebrated the {adj} victory in the {noun} championship.",
        "The {adj} team dominated {noun} competition rankings.",
        "Sports analytics revealed {adj} patterns in {noun} performance.",
        "The {adj} tournament attracted {noun} competitors worldwide.",
        "Equipment {noun} innovation enables {adj} athletic performance.",
        "The {adj} league expanded its {noun} schedule this year.",
        "Youth {noun} programs develop {adj} fundamental skills.",
    ],
    "politics": [
        "The {adj} policy reform addresses {noun} challenges.",
        "Legislators debated the {adj} {noun} regulation bill.",
        "The {adj} election campaign focused on {noun} issues.",
        "Diplomatic {noun} negotiations achieved {adj} progress.",
        "The {adj} administration proposed {noun} budget allocations.",
        "Public opinion polls show {adj} support for {noun} policies.",
        "The {adj} committee reviewed {noun} oversight procedures.",
        "International {noun} cooperation promotes {adj} stability.",
        "The {adj} amendment strengthens {noun} protections.",
        "Constitutional {noun} scholars analyzed the {adj} ruling.",
    ],
    "entertainment": [
        "The {adj} film received {noun} nominations at the festival.",
        "Critics praised the {adj} performance in the {noun} production.",
        "The {adj} series attracted {noun} viewers on opening night.",
        "Streaming {noun} platforms release {adj} original content.",
        "The {adj} concert featured {noun} musical arrangements.",
        "Gaming {noun} studios developed {adj} immersive experiences.",
        "The {adj} exhibition showcases {noun} contemporary works.",
        "Award-winning {noun} directors create {adj} storytelling.",
        "The {adj} festival celebrates {noun} cultural diversity.",
        "Virtual {noun} events offer {adj} interactive entertainment.",
    ],
    "environment": [
        "The {adj} conservation effort protects {noun} habitats.",
        "Climate {noun} data shows {adj} warming trends.",
        "The {adj} renewable energy project reduces {noun} emissions.",
        "Sustainability {noun} reports indicate {adj} progress.",
        "The {adj} recycling program processes {noun} materials.",
        "Ocean {noun} research reveals {adj} ecosystem changes.",
        "The {adj} reforestation initiative restores {noun} biodiversity.",
        "Air quality {noun} monitoring detects {adj} pollution levels.",
        "The {adj} environmental regulation limits {noun} discharge.",
        "Wildlife {noun} surveys document {adj} population trends.",
    ],
    "history": [
        "The {adj} archaeological discovery revealed {noun} artifacts.",
        "Historians debated the {adj} impact of {noun} events.",
        "The {adj} manuscript contains {noun} records from the era.",
        "Ancient {noun} civilizations developed {adj} technologies.",
        "The {adj} exhibition displays {noun} artifacts from the period.",
        "Documentary {noun} evidence supports the {adj} hypothesis.",
        "The {adj} revolution transformed {noun} social structures.",
        "Cultural {noun} heritage preservation requires {adj} methods.",
        "The {adj} dynasty established {noun} administrative systems.",
        "Archaeological {noun} excavations uncovered {adj} settlements.",
    ],
    "art": [
        "The {adj} painting explores {noun} themes through color.",
        "Contemporary {noun} artists challenge {adj} aesthetic norms.",
        "The {adj} sculpture represents {noun} human experiences.",
        "Digital {noun} art combines {adj} technology and creativity.",
        "The {adj} gallery features {noun} works from emerging artists.",
        "Art {noun} collectors value {adj} provenance documentation.",
        "The {adj} installation transforms {noun} spatial perception.",
        "Photography {noun} exhibitions capture {adj} moments in time.",
        "The {adj} mural project beautifies {noun} urban spaces.",
        "Abstract {noun} compositions convey {adj} emotional depth.",
    ],
    "music": [
        "The {adj} album features {noun} compositions and arrangements.",
        "Musicians explored {adj} techniques in {noun} performance.",
        "The {adj} symphony orchestra premiered {noun} works.",
        "Music {noun} education programs foster {adj} creativity.",
        "The {adj} genre blends {noun} influences from multiple cultures.",
        "Concert {noun} venues host {adj} live performances.",
        "The {adj} recording session captured {noun} acoustic quality.",
        "Emerging {noun} artists showcase {adj} innovative styles.",
        "The {adj} festival lineup includes {noun} headliners.",
        "Music {noun} therapy provides {adj} therapeutic benefits.",
    ],
    "literature": [
        "The {adj} novel explores {noun} themes with depth.",
        "Literary {noun} critics analyzed the {adj} narrative structure.",
        "The {adj} poetry collection captures {noun} emotional landscapes.",
        "Contemporary {noun} authors address {adj} social issues.",
        "The {adj} biography reveals {noun} details about the subject.",
        "Book {noun} clubs discuss {adj} literary works monthly.",
        "The {adj} anthology compiles {noun} short stories.",
        "Publishing {noun} houses promote {adj} diverse voices.",
        "The {adj} memoir recounts {noun} personal experiences.",
        "Literary {noun} festivals celebrate {adj} writing traditions.",
    ],
}

_ADJS = [
    "innovative", "remarkable", "significant", "comprehensive", "advanced",
    "novel", "groundbreaking", "robust", "promising", "notable",
    "emerging", "sophisticated", "dynamic", "strategic", "impressive",
    "cutting-edge", "sustainable", "transformative", "compelling", "exceptional",
    "pivotal", "versatile", "progressive", "ambitious", "resilient",
    "unprecedented", "adaptive", "efficient", "integrated", "collaborative",
]

_NOUNS = {
    "technology": ["system", "platform", "network", "interface", "module", "database", "pipeline", "server", "protocol", "computing"],
    "science": ["molecular", "particle", "cellular", "spectral", "quantum", "thermal", "chemical", "optical", "neural", "genetic"],
    "business": ["market", "investment", "revenue", "corporate", "industry", "enterprise", "financial", "commercial", "startup", "venture"],
    "health": ["patient", "clinical", "medical", "therapeutic", "diagnostic", "cardiovascular", "neurological", "immunological", "surgical", "rehabilitation"],
    "education": ["academic", "curriculum", "instructional", "pedagogical", "assessment", "literacy", "cognitive", "vocational", "interdisciplinary", "experiential"],
    "travel": ["coastal", "mountain", "tropical", "cultural", "scenic", "historic", "urban", "wilderness", "island", "adventure"],
    "food": ["artisan", "gourmet", "seasonal", "traditional", "fusion", "organic", "savory", "aromatic", "craft", "culinary"],
    "sports": ["athletic", "championship", "competitive", "training", "endurance", "tactical", "tournament", "fitness", "league", "performance"],
    "politics": ["legislative", "electoral", "diplomatic", "constitutional", "governmental", "regulatory", "democratic", "parliamentary", "judicial", "bipartisan"],
    "entertainment": ["cinematic", "theatrical", "musical", "digital", "animated", "streaming", "production", "creative", "artistic", "multimedia"],
    "environment": ["ecological", "atmospheric", "marine", "terrestrial", "aquatic", "geological", "biodiversity", "watershed", "carbon", "habitat"],
    "history": ["medieval", "ancient", "colonial", "imperial", "prehistoric", "archaeological", "Renaissance", "Victorian", "Byzantine", "Mesopotamian"],
    "art": ["abstract", "figurative", "conceptual", "expressionist", "minimalist", "surrealist", "impressionist", "contemporary", "postmodern", "sculptural"],
    "music": ["orchestral", "acoustic", "rhythmic", "harmonic", "melodic", "vocal", "instrumental", "symphonic", "jazz", "classical"],
    "literature": ["narrative", "poetic", "fictional", "dramatic", "allegorical", "autobiographical", "satirical", "philosophical", "gothic", "romantic"],
}


def generate_sentences(n: int, seed: int = 42, categories: Optional[List[str]] = None) -> List[Tuple[str, str]]:
    """Generate n diverse sentences with category labels.

    Returns list of (sentence, category) tuples.
    """
    rng = random.Random(seed)
    cats = categories or STS_CATEGORIES
    results = []

    for i in range(n):
        cat = cats[i % len(cats)]
        templates = _TEMPLATES[cat]
        template = rng.choice(templates)
        adj = rng.choice(_ADJS)
        noun = rng.choice(_NOUNS[cat])
        pct = rng.randint(5, 95)
        sentence = template.format(adj=adj, noun=noun, pct=pct)
        results.append((sentence, cat))

    rng.shuffle(results)
    return results


def generate_domain_sentences(domain: str, n: int, seed: int = 42) -> List[str]:
    """Generate n sentences from a specific domain."""
    rng = random.Random(seed)
    templates = _TEMPLATES.get(domain, _TEMPLATES["technology"])
    nouns = _NOUNS.get(domain, _NOUNS["technology"])
    results = []
    for _ in range(n):
        template = rng.choice(templates)
        adj = rng.choice(_ADJS)
        noun = rng.choice(nouns)
        pct = rng.randint(5, 95)
        results.append(template.format(adj=adj, noun=noun, pct=pct))
    return results


def generate_queries(sentences: List[str], n_queries: int, seed: int = 42) -> List[Tuple[str, int]]:
    """Generate queries by paraphrasing sentences.

    Returns list of (query, ground_truth_index) tuples.
    """
    rng = random.Random(seed)
    prefixes = [
        "Tell me about ", "What do we know about ", "Find information on ",
        "Retrieve the passage about ", "Search for details on ",
        "What was discussed regarding ", "Look up ", "Show me ",
    ]
    results = []
    indices = rng.sample(range(len(sentences)), min(n_queries, len(sentences)))
    for idx in indices:
        # Extract key content from sentence
        words = sentences[idx].split()
        # Take middle portion as query seed
        mid = len(words) // 2
        key_words = " ".join(words[max(0, mid - 4):mid + 4])
        prefix = rng.choice(prefixes)
        results.append((prefix + key_words, idx))
    return results
