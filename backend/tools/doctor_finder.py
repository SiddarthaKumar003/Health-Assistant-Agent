import logging
import os
from math import asin, cos, radians, sin, sqrt
from typing import Dict, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PLACES_URL = "https://places.googleapis.com/v1/places:searchText"
SEARCH_RADIUS_METERS = 10000.0
MAX_RESULTS = 6

FIELDS = ",".join(
    "places." + field
    for field in (
        "displayName",
        "formattedAddress",
        "location",
        "googleMapsUri",
        "websiteUri",
        "nationalPhoneNumber",
        "currentOpeningHours.openNow",
        "rating",
        "userRatingCount",
    )
)


def _distance_km(lat1, lon1, lat2, lon2) -> float:
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    a = (
        sin((lat2 - lat1) / 2) ** 2
        + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371 * asin(sqrt(a))


def search_doctors(
    specialty: str,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    location: str = "",
    prefer_text: bool = False,
) -> Dict:
    """
    Find real healthcare providers through Google Places.

    Uses coordinates when available, otherwise a typed city or area.
    Only the specialty and location are sent to Google, never the symptoms.

    status is one of: ok, empty, needs_location, not_configured, error
    """

    def outcome(status, results=()):
        return {
            "status": status,
            "specialty": specialty,
            "results": list(results),
        }

    has_coordinates = latitude is not None and longitude is not None
    use_coordinates = has_coordinates and not (prefer_text and location)

    if not use_coordinates and not location:
        return outcome("needs_location")

    api_key = os.getenv("GOOGLE_MAPS_API_KEY")
    if not api_key:
        return outcome("not_configured")

    payload = {"textQuery": specialty, "pageSize": MAX_RESULTS}
    if use_coordinates:
        payload["rankPreference"] = "DISTANCE"
        payload["locationBias"] = {
            "circle": {
                "center": {"latitude": latitude, "longitude": longitude},
                "radius": SEARCH_RADIUS_METERS,
            }
        }
    else:
        payload["textQuery"] = f"{specialty} in {location}"

    try:
        response = httpx.post(
            PLACES_URL,
            headers={"X-Goog-Api-Key": api_key, "X-Goog-FieldMask": FIELDS},
            json=payload,
            timeout=10,
        )
        response.raise_for_status()
        places = response.json().get("places", [])
    except httpx.HTTPStatusError as exc:
        logger.warning(
            "Google Places returned HTTP %s: %s",
            exc.response.status_code,
            exc.response.text[:500],
        )
        return outcome("error")
    except (httpx.RequestError, ValueError) as exc:
        logger.warning("Google Places request failed: %s", type(exc).__name__)
        return outcome("error")

    results = []
    for place in places:
        point = place.get("location", {})
        distance = None
        if use_coordinates and "latitude" in point and "longitude" in point:
            distance = round(
                _distance_km(
                    latitude, longitude, point["latitude"], point["longitude"]
                ),
                1,
            )
        results.append(
            {
                "name": place.get("displayName", {}).get("text", "Unnamed"),
                "address": place.get("formattedAddress"),
                "phone": place.get("nationalPhoneNumber"),
                "website": place.get("websiteUri"),
                "maps_url": place.get("googleMapsUri"),
                "rating": place.get("rating"),
                "reviews": place.get("userRatingCount"),
                "open_now": place.get("currentOpeningHours", {}).get("openNow"),
                "distance_km": distance,
            }
        )

    return outcome("ok" if results else "empty", results)
