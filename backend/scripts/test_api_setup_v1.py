import sys
import unittest

from fastapi.testclient import TestClient

from app.api_main import create_app
from app.core.api_config import settings


class APISetupTests(unittest.TestCase):

    def setUp(self):

        self.client = TestClient(
            create_app(),
            base_url="http://localhost"
        )

    def tearDown(self):

        self.client.close()

    # TEST 1: Root endpoint
    def test_root_redirects_to_swagger(self):

        response = self.client.get(
            "/",
            follow_redirects=False
        )

        self.assertEqual(response.status_code, 307)
        self.assertEqual(
            response.headers["location"],
            "/docs"
        )

    # TEST 2: Swagger and OpenAPI
    def test_swagger_and_openapi(self):

        response = self.client.get("/docs")

        self.assertEqual(response.status_code, 200)

        response = self.client.get("/openapi.json")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            set(response.json()["paths"]),
            {
                "/api/v1/system/health",
                "/api/v1/system/info"
            }
        )

    # TEST 3: API health
    def test_health_liveness_only(self):

        response = self.client.get(
            "/api/v1/system/health"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json(),
            {
                "service": "icu-insights-api",
                "status": "ok",
                "scope": "api_liveness_only",
                "phase": "11.1",
                "research_only": True,
                "assessments_enabled": False,
                "model_checked": False,
                "database_checked": False
            }
        )

    # TEST 4: System information
    def test_public_info(self):

        response = self.client.get(
            "/api/v1/system/info"
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(
            result["api_prefix"],
            "/api/v1"
        )

        self.assertEqual(result["phase"], "11.1")

        self.assertTrue(result["research_only"])

        self.assertFalse(
            result["assessments_enabled"]
        )

        self.assertEqual(
            result["planned_model_version"],
            "v3_1_random_forest"
        )

    # TEST 5: Invalid endpoint and method
    def test_unknown_route_and_method(self):

        response = self.client.get(
            "/api/v1/unknown"
        )

        self.assertEqual(response.status_code, 404)

        response = self.client.post(
            "/api/v1/system/health"
        )

        self.assertEqual(response.status_code, 405)

    # TEST 6: Assessment API isolation
    def test_assessment_routes_not_exposed(self):

        endpoints = [
            "/api/v1/assessments/manual",
            "/api/v1/assessments/database"
        ]

        for endpoint in endpoints:

            response = self.client.post(
                endpoint,
                json={}
            )

            self.assertEqual(
                response.status_code,
                404
            )

    # TEST 7: Allowed Vue.js origins
    def test_allowed_vue_origins(self):

        for origin in settings.allowed_origins:

            with self.subTest(origin=origin):

                response = self.client.get(
                    "/api/v1/system/health",
                    headers={"Origin": origin}
                )

                self.assertEqual(
                    response.status_code,
                    200
                )

                self.assertEqual(
                    response.headers.get(
                        "access-control-allow-origin"
                    ),
                    origin
                )

    # TEST 8: Allowed CORS preflight
    def test_allowed_preflight(self):

        response = self.client.options(
            "/api/v1/system/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "content-type"
            }
        )

        self.assertEqual(response.status_code, 200)

    # TEST 9: Unapproved origin
    def test_unapproved_origin_preflight(self):

        response = self.client.options(
            "/api/v1/system/health",
            headers={
                "Origin": "https://unapproved.invalid",
                "Access-Control-Request-Method": "GET"
            }
        )

        self.assertEqual(response.status_code, 400)

        self.assertIsNone(
            response.headers.get(
                "access-control-allow-origin"
            )
        )

    # TEST 10: No model or database access
    def test_no_ml_agents_or_database_import(self):

        forbidden_modules = (
            "app.ml",
            "app.agents",
            "app.database"
        )

        loaded_modules = [

            name for name in sys.modules

            if any(
                name == prefix
                or name.startswith(prefix + ".")
                for prefix in forbidden_modules
            )
        ]

        self.assertEqual(
            loaded_modules,
            [],
            f"Unexpected imports: {loaded_modules}"
        )


if __name__ == "__main__":

    print("\nMIMIC-IV PHASE 11.1 API SETUP TEST")
    print("=" * 60)

    unittest.main(verbosity=2)