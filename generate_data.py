import pandas as pd
import random

# Common phrases for spam and ham
spam_phrases = [
    "WINNER!! As a valued network customer you have been selected to receivea prize reward!",
    "URGENT! Your mobile number has been awarded a bonus prize.",
    "Claim your free gift card now by clicking this link.",
    "Congratulations! You've won a $1,000 Walmart gift card. Go to http://bit.ly/claim now.",
    "Your account has been temporarily locked. Please verify your identity.",
    "Get rich quick! Work from home and make $5000 a week.",
    "Exclusive offer just for you. Buy one get one free on all products.",
    "You have a pending package delivery. Click here to track.",
    "Meet hot singles in your area tonight!",
    "Limited time offer: Get 90% off your next purchase.",
    "Double your crypto in 24 hours! Send BTC to this address.",
    "Your Netflix account is on hold. Update your payment details.",
    "Cheap loans available now! No credit check required.",
    "You are the lucky winner of our daily sweepstakes.",
    "Please update your banking information to avoid account suspension."
]

ham_phrases = [
    "Hey, what time are we meeting tomorrow?",
    "Can you send me the report by EOD?",
    "I'll be running about 10 minutes late, see you soon.",
    "Don't forget to buy milk on your way home.",
    "The meeting has been rescheduled to 3 PM.",
    "Are we still on for lunch?",
    "Thanks for the update. Let's catch up later.",
    "I finished the assignment. Can you review it?",
    "Happy Birthday! Hope you have a great day.",
    "Just confirming our appointment for next Tuesday.",
    "Let me know if you need any help with that project.",
    "The weather is lovely today, want to go for a walk?",
    "I'll call you back in five minutes.",
    "Did you see the game last night? Crazy ending!",
    "Please find the attached document for your review."
]

data = []

# Generate 150 Spam and 150 Ham messages with slight variations
for _ in range(150):
    text = random.choice(spam_phrases)
    # Add some random noise
    if random.random() > 0.5:
        text += " Call " + str(random.randint(1000000, 9999999)) + " now!"
    data.append({"text": text, "label": "spam"})
    
for _ in range(150):
    text = random.choice(ham_phrases)
    if random.random() > 0.5:
        text += " " + random.choice(["Thanks.", "Talk later.", "Cheers!", "- John"])
    data.append({"text": text, "label": "ham"})

# Shuffle the data
random.shuffle(data)

df = pd.DataFrame(data)
df.to_csv("dataset/sample_spam_data.csv", index=False)
print("Generated dataset/sample_spam_data.csv with 300 records.")
