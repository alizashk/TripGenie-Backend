
import os
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from google import genai
from google.genai import types


# Load environment variables
load_dotenv()


# Initialize FastAPI
app = FastAPI(
    title="TripGenie AI",
    description="AI-Powered Travel Planner",
    version="1.0"
)


# Enable frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://localhost:8081",
        "http://127.0.0.1:8081",
        "https://trip-genie-ai-orcin.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Trip request model
class TripRequest(BaseModel):
    destination: str
    starting_city: str = "Not specified"
    start_date: str
    end_date: str
    travelers: int = 1
    budget_inr: float
    travel_style: str = "Balanced"
    interests: str = "Sightseeing"


# Home route
@app.get("/")
def home():
    return {
        "message": "Welcome to TripGenie AI",
        "status": "Python backend is running"
    }


# Health check
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "application": "TripGenie AI"
    }


# Generate AI travel itinerary
@app.post("/generate-trip")
def generate_trip(trip: TripRequest):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or api_key == "YOUR_ACTUAL_API_KEY":
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing. Check your backend .env file."
        )

    try:

        # Initialize Gemini client
        client = genai.Client(api_key=api_key)

        # Create personalized travel prompt
        prompt = f"""
You are TripGenie AI, an expert travel planner.

Create a detailed and practical travel itinerary.

TRIP DETAILS:

Destination: {trip.destination}
Starting City: {trip.starting_city}
Start Date: {trip.start_date}
End Date: {trip.end_date}
Number of Travellers: {trip.travelers}
Total Budget: â‚¹{trip.budget_inr}
Travel Style: {trip.travel_style}
Interests: {trip.interests}

INCLUDE THE FOLLOWING:

1. Trip overview.
2. Day-wise travel itinerary.
3. Morning, afternoon and evening activities.
4. Tourist attractions and local food suggestions.
5. Estimated transportation expenses.
6. Estimated accommodation expenses.
7. Estimated food expenses.
8. Total estimated budget breakdown in INR.
9. Destination-specific packing checklist.
10. Useful travel tips.

IMPORTANT INSTRUCTIONS:

- Keep the plan within the user's total budget as far as practical.
- Consider the travel dates and number of travellers.
- Clearly label all costs as estimates.
- Do not claim live availability or current opening hours.
- Use simple language and clear headings.
- Avoid unrealistic or unsupported price claims.
"""

        # Generate content with automatic retries for temporary errors
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(
                        initial_delay=2.0,
                        max_delay=10.0,
                        attempts=3,
                        http_status_codes=[503]
                    ),
                    timeout=120000
                )
            )
        )

        # Check AI response
        if not response.text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty response. Please try again."
            )

        return {
            "success": True,
            "destination": trip.destination,
            "trip_plan": response.text
        }

    except HTTPException:
        raise

    except Exception as e:

        error_message = str(e)

        if "503" in error_message or "UNAVAILABLE" in error_message:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Gemini AI is temporarily experiencing high demand. "
                    "Please wait a little and try generating your trip again."
                )
            )

        raise HTTPException(
            status_code=500,
            detail=f"Trip generation failed: {error_message}"
        )


# AI Destination Recommendation Request
class DestinationRequest(BaseModel):
    starting_city: str = "Pune"
    budget_inr: float
    travelers: int = 1
    travel_style: str = "Balanced"
    interests: str = "Nature, sightseeing"
    duration_days: int = 5


# Generate AI destination recommendations
@app.post("/recommend-destinations")
def recommend_destinations(request: DestinationRequest):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing."
        )

    try:
        client = genai.Client(api_key=api_key)

        prompt = f"""
You are TripGenie AI, an expert travel recommendation assistant.

Recommend 6 suitable travel destinations for this user.

USER PREFERENCES:

Starting City: {request.starting_city}
Total Budget in INR: â‚¹{request.budget_inr}
Number of Travellers: {request.travelers}
Travel Style: {request.travel_style}
Interests: {request.interests}
Trip Duration: {request.duration_days} days

REQUIREMENTS:

1. Recommend a mix of Indian and international destinations
   where practical within the given budget.
2. Give the destination name and country.
3. Explain why each destination is suitable.
4. Suggest 2-3 attractions at each destination.
5. Give an estimated total trip cost in INR for all travellers.
6. Mention the best travel experience for each destination.
7. Rank recommendations by suitability for the user's budget
   and interests.
8. Clearly label all prices as estimates.
9. Do not claim live flight, hotel or ticket availability.
10. Do not invent guaranteed travel costs.

FORMAT:

Use clear Markdown headings and bullet points.
Keep the recommendations informative and easy to understand.
"""

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(
                        initial_delay=2.0,
                        max_delay=10.0,
                        attempts=3,
                        http_status_codes=[503]
                    ),
                    timeout=120000
                )
            )
        )

        if not response.text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned no recommendations."
            )

        return {
            "success": True,
            "recommendations": response.text
        }

    except HTTPException:
        raise

    except Exception as e:
        error_message = str(e)

        if "503" in error_message or "UNAVAILABLE" in error_message:
            raise HTTPException(
                status_code=503,
                detail="Gemini is temporarily busy. Please try again later."
            )

        raise HTTPException(
            status_code=500,
            detail=f"Recommendation generation failed: {error_message}"
        )




