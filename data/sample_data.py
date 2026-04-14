"""
Sample INDI-PROP style data for demonstration.
Replace with actual dataset when available.
Format mirrors the real INDI-PROP annotation schema.
"""

NARRATIVE_TAXONOMY = {
    "CAA": {
        "Pro-Govt": [
            "Glorification of CAA",
            "Glorification of the central government",
            "Vilification of the opposition",
            "Opposition spreading misinformation and fear",
            "Anti-CAA protests are a pre-planned and funded conspiracy",
            "Framing Anti-CAA protests as Subversive, Anti-Hindu, or Misguided",
            "Delegitimization of Critics",
        ],
        "Pro-Opp": [
            "Vilification of CAA",
            "Vilification of the central government",
            "Glorifying Anti-CAA protesters",
            "Framing Anti-CAA protesters as victims",
        ],
    },
    "Farmers": {
        "Pro-Govt": [
            "Glorification of the central government",
            "Vilification of the opposition",
            "Justifying farm laws by critiquing current policies",
            "Criticizing global figures and celebrities",
        ],
        "Pro-Opp": [
            "Vilification of the central government",
            "Depicting farmers as victims",
            "Framing Anti-Farm Law protests as subversive",
            "Accusing media and government of manipulation",
            "Emphasizing global and celebrity endorsements",
        ],
    },
}

COARSE_TECHNIQUES = {
    "G1: Emotional Manipulation": [
        "Appeal to Emotion, Fear, Prejudice",
        "Loaded Language",
        "Flag-Waving",
        "Name Calling and Labeling",
        "Glittering Generalities",
        "Slogans",
    ],
    "G2: Distraction and Misdirection": [
        "Red Herring",
        "Whataboutism",
        "Obfuscation, intentional vagueness",
        "Straw Man",
    ],
    "G3: Simplistic Thinking": [
        "Causal Oversimplification",
        "Black-and-white Fallacy",
        "Thought-Terminating Clichés",
        "Assertion",
    ],
    "G4: Attack and Defamation": [
        "Name Calling and Labeling",
        "Smears",
        "Reductio ad Hitlerum",
    ],
    "G5: Manipulation through Popularity": [
        "Appeal to Authority",
        "Bandwagon",
    ],
    "G6: Misrepresentation and Distortion": [
        "Straw Man",
        "Exaggeration and Minimization",
    ],
    "G7: Undermining Trust": [
        "Doubt",
        "Obfuscation, intentional vagueness",
    ],
}

# Sample articles for demo/testing (replace with real INDI-PROP data)
SAMPLE_ARTICLES = [
    # ---- CAA Pro-Govt Articles ----
    {
        "id": 1,
        "event": "CAA",
        "text": (
            "The Citizenship Amendment Act is a historic and compassionate legislation "
            "that protects persecuted minorities from Pakistan, Bangladesh, and Afghanistan. "
            "The government has clarified multiple times that it has absolutely nothing to do "
            "with Indian Muslims. Those who are spreading fear are doing so for political gains. "
            "This law is India's civilizational duty to shelter the oppressed."
        ),
        "bias": "Pro-Govt",
        "narratives": ["Glorification of CAA", "Opposition spreading misinformation and fear"],
        "techniques": ["Assertion", "Loaded Language", "Flag-Waving"],
        "split": "train",
    },
    {
        "id": 2,
        "event": "CAA",
        "text": (
            "The BJP-led government has once again proven its commitment to India's cultural "
            "heritage by standing firm on the CAA despite manufactured protests. The opposition "
            "leaders who oppose this act are doing so only to appease their vote banks. "
            "They failed the minorities for decades and now pretend to be their saviours. "
            "The government stands as a beacon of national sovereignty."
        ),
        "bias": "Pro-Govt",
        "narratives": [
            "Glorification of the central government",
            "Vilification of the opposition",
        ],
        "techniques": ["Smears", "Name Calling and Labeling", "Glittering Generalities"],
        "split": "train",
    },
    {
        "id": 3,
        "event": "CAA",
        "text": (
            "Investigations have revealed that the so-called spontaneous anti-CAA protests "
            "were planned months before the Act was even passed. Foreign agencies and NGOs "
            "have been funding these disruptions as part of a coordinated attempt to destabilize "
            "India. The chaos seen on the streets is not organic — it is an orchestrated effort "
            "against India's national interest."
        ),
        "bias": "Pro-Govt",
        "narratives": ["Anti-CAA protests are a pre-planned and funded conspiracy"],
        "techniques": ["Causal Oversimplification", "Doubt", "Assertion"],
        "split": "train",
    },
    # ---- CAA Pro-Opp Articles ----
    {
        "id": 4,
        "event": "CAA",
        "text": (
            "The Citizenship Amendment Act is a deeply discriminatory law that violates the "
            "constitutional guarantee of equality. By explicitly excluding Muslims, it legitimizes "
            "religious discrimination under the guise of compassion. This Act dismantles India's "
            "secular foundation and threatens the citizenship rights of millions. "
            "The government treats peaceful protesters as enemies of the state."
        ),
        "bias": "Pro-Opp",
        "narratives": [
            "Vilification of CAA",
            "Vilification of the central government",
        ],
        "techniques": ["Loaded Language", "Appeal to Emotion, Fear, Prejudice", "Assertion"],
        "split": "train",
    },
    {
        "id": 5,
        "event": "CAA",
        "text": (
            "The women of Shaheen Bagh became the conscience of the nation. Young students, "
            "grandmothers, and children sat peacefully for months in the winter cold, defending "
            "democracy and the Constitution. These protesters face jail for exercising free speech. "
            "The government's crackdown on dissent shows its authoritarian face. "
            "Anti-CAA protesters are brave defenders of India's democratic soul."
        ),
        "bias": "Pro-Opp",
        "narratives": [
            "Glorifying Anti-CAA protesters",
            "Framing Anti-CAA protesters as victims",
        ],
        "techniques": [
            "Appeal to Emotion, Fear, Prejudice",
            "Loaded Language",
            "Flag-Waving",
        ],
        "split": "train",
    },
    # ---- CAA Neutral Articles ----
    {
        "id": 6,
        "event": "CAA",
        "text": (
            "The Parliament passed the Citizenship Amendment Bill on December 11, 2019, "
            "with 311 votes in favour and 80 against in the Lok Sabha. The Act grants citizenship "
            "to Hindu, Sikh, Buddhist, Jain, Parsi, and Christian immigrants from Pakistan, "
            "Bangladesh, and Afghanistan who entered India before December 31, 2014. "
            "Protests erupted in several cities following the passage of the law."
        ),
        "bias": "Neutral",
        "narratives": [],
        "techniques": [],
        "split": "train",
    },
    # ---- Farmers Protest Pro-Opp Articles ----
    {
        "id": 7,
        "event": "Farmers",
        "text": (
            "Elderly farmers have spent months on the streets in freezing winters, fighting "
            "for their rights against unjust farm laws. Hundreds have died during the protest "
            "yet their voices remain unheard by those in power. The government silences farmers "
            "instead of hearing their pain. The media runs government-fed lies about farmers' "
            "violence while independent journalists face harassment for showing ground truth."
        ),
        "bias": "Pro-Opp",
        "narratives": [
            "Depicting farmers as victims",
            "Accusing media and government of manipulation",
        ],
        "techniques": [
            "Appeal to Emotion, Fear, Prejudice",
            "Loaded Language",
            "Smears",
        ],
        "split": "train",
    },
    {
        "id": 8,
        "event": "Farmers",
        "text": (
            "Global icons including Rihanna, Greta Thunberg, and many others have expressed "
            "solidarity with India's farmers. The world is watching as farmers fight for justice. "
            "Global rallies and NGO statements validate the moral legitimacy of this movement. "
            "The international community stands with the farmers' demand for fair minimum support prices."
        ),
        "bias": "Pro-Opp",
        "narratives": ["Emphasizing global and celebrity endorsements"],
        "techniques": ["Bandwagon", "Appeal to Authority", "Flag-Waving"],
        "split": "train",
    },
    # ---- Farmers Protest Pro-Govt Articles ----
    {
        "id": 9,
        "event": "Farmers",
        "text": (
            "The Prime Minister's landmark farm reform vision will finally free farmers from "
            "the clutches of middlemen. These laws mark a new era of prosperity for rural India. "
            "For decades, farmers were trapped in the APMC monopoly that benefited brokers, not farmers. "
            "The opposition leaders who incite unrest are the same people who failed farmers for "
            "60 years and now pretend to care about their welfare."
        ),
        "bias": "Pro-Govt",
        "narratives": [
            "Glorification of the central government",
            "Justifying farm laws by critiquing current policies",
            "Vilification of the opposition",
        ],
        "techniques": ["Smears", "Glittering Generalities", "Assertion"],
        "split": "train",
    },
    # ---- Test Split Articles ----
    {
        "id": 10,
        "event": "CAA",
        "text": (
            "The reality is that CAA is India's moral obligation towards persecuted minorities. "
            "Critics who call it unconstitutional expose their own deep-rooted prejudice. "
            "The law has nothing to do with Indian Muslims as clarified by the Home Ministry. "
            "Opposition parties are deliberately misleading citizens to fuel communal tensions "
            "for electoral gains. False propaganda is misleading citizens about CAA's true intent."
        ),
        "bias": "Pro-Govt",
        "narratives": [
            "Glorification of CAA",
            "Opposition spreading misinformation and fear",
            "Delegitimization of Critics",
        ],
        "techniques": ["Assertion", "Smears", "Loaded Language"],
        "split": "test",
    },
    {
        "id": 11,
        "event": "Farmers",
        "text": (
            "Protesters continue to die but the government remains unmoved. The Lakhimpur Kheri "
            "violence exposed the true face of the administration. Rahul Gandhi questioned the "
            "Prime Minister's silence on the alleged murders of farmers. The government's arrogance "
            "and indifference towards the farming community is both shameful and dangerous."
        ),
        "bias": "Pro-Opp",
        "narratives": [
            "Depicting farmers as victims",
            "Vilification of the central government",
        ],
        "techniques": [
            "Appeal to Emotion, Fear, Prejudice",
            "Name Calling and Labeling",
            "Loaded Language",
        ],
        "split": "test",
    },
    {
        "id": 12,
        "event": "CAA",
        "text": (
            "Three new farm bills were introduced by the government in the Monsoon session "
            "of Parliament. The bills received support from NDA allies but faced opposition "
            "from several regional parties. Farmers' unions called for a nationwide strike "
            "in response. The Supreme Court later stayed the implementation of the laws."
        ),
        "bias": "Neutral",
        "narratives": [],
        "techniques": [],
        "split": "test",
    },
]


def get_train_data():
    return [a for a in SAMPLE_ARTICLES if a["split"] == "train"]


def get_test_data():
    return [a for a in SAMPLE_ARTICLES if a["split"] == "test"]


def get_all_bias_labels():
    return ["Pro-Govt", "Pro-Opp", "Neutral"]


def get_narrative_labels(event, bias):
    if bias == "Neutral":
        return []
    return NARRATIVE_TAXONOMY.get(event, {}).get(bias, [])
