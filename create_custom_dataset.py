def create_custom_dataset(self):
    """Create a custom dataset with strong sentiment examples"""
    texts = []
    labels = []
    
    # ========== STRONG POSITIVE EXAMPLES (2) ==========
    positive_examples = [
        "I love this class", "I love this course", "This is the best course ever",
        "The teacher is amazing and very helpful", "Best teacher ever",
        "Excellent course material", "Outstanding professor", "Fantastic learning experience",
        "I really enjoyed this class", "Perfect course", "Great learning experience",
        "Highly recommend this course", "The lecturer explains concepts very clearly",
        "Very informative and engaging", "Excellent facilities and resources",
        "The professor is fantastic", "This course exceeded my expectations",
        "Very well organized course", "The teaching methods are very effective",
        "I learned so much from this course", "Very helpful lecturer", "Great course material",
        "The practical sessions are extremely helpful", "The course structure is well organized",
        "Very supportive staff", "Excellent teaching style", "Wonderful teaching",
        "Absolutely amazing teacher", "Great teacher", "Excellent professor",
        "Love this class", "Amazing course", "Best professor ever",
        "Teachers are great people", "The instructors are wonderful",
        "The staff is very helpful and kind",
    ]
    
    # ========== STRONG NEGATIVE EXAMPLES (0) - EXPANDED ==========
    negative_examples = [
        "I hate this course", "This course is terrible", "Worst class ever",
        "The lecturer is rude and unhelpful", "Very disappointed with this course",
        "Poor teaching quality", "The professor is awful", "This is horrible",
        "I absolutely hate this class", "Complete waste of time", "Terrible experience",
        "Very poor organization", "The grading is unfair", "No practical sessions",
        "The course content is outdated", "The lecturer is always late",
        "Bad teaching", "Very disappointed", "The instructor doesn't care",
        "Very frustrating course", "The assignments are pointless", "Hate this class",
        "Worst professor ever", "Useless course", "Awful teaching", "Terrible professor",
        
        # NEW: Teacher-focused negative examples
        "Teachers are bad people",
        "The teachers are terrible people",
        "The staff are horrible",
        "The instructors are awful",
        "Teachers are rude and disrespectful",
        "The teaching staff is terrible",
        "All the teachers are bad",
        "The professors are mean people",
        "Teachers don't care about students",
        "The instructors are the worst",
        "Bad teachers everywhere",
        "The faculty is terrible",
        "Teachers are unhelpful and mean",
        "The professor is a bad person",
        "I hate my teachers",
        "The instructors are disrespectful",
        "Teachers have no respect for students",
        "The staff is very rude",
        "Bad professors who don't teach well",
    ]
    
    # ========== NEUTRAL EXAMPLES (1) ==========
    neutral_examples = [
        "The course is okay", "Average teaching methods", "The facilities are decent",
        "The lecturer is sometimes helpful", "The course material is satisfactory",
        "Neither good nor bad", "The assignments are manageable", "The pace is acceptable",
        "Overall average experience", "The course meets basic expectations",
        "Nothing exceptional", "It's an average class", "The course is fine",
        "Could be better", "Mediocre at best", "The class is alright", "It's decent enough",
        "Standard course material", "It's acceptable", "Not great not bad",
        "So-so experience", "Just another course", "Nothing special", "Okay course",
        "Teachers are okay", "The staff is average", "Professors are fine",
    ]
    
    # Add each example 150 times (increased for better learning)
    for _ in range(150):
        for example in positive_examples:
            texts.append(example)
            labels.append(2)
        for example in negative_examples:
            texts.append(example)
            labels.append(0)
        for example in neutral_examples:
            texts.append(example)
            labels.append(1)
    
    # Add variations with intensifiers
    intensifiers = ['very ', 'really ', 'absolutely ', 'extremely ']
    for example in positive_examples[:40]:
        for intensifier in intensifiers:
            texts.append(f"{intensifier}{example}")
            labels.append(2)
    
    for example in negative_examples[:40]:
        for intensifier in intensifiers:
            texts.append(f"{intensifier}{example}")
            labels.append(0)
    
    print(f"   Created {len(texts)} custom examples")
    print(f"   Positive: {labels.count(2)}")
    print(f"   Neutral: {labels.count(1)}")
    print(f"   Negative: {labels.count(0)}")
    
    return texts, labels