from locust import FastHttpUser, between, task


class AqiApiUser(FastHttpUser):
    wait_time = between(0.1, 0.5)
    host = "http://localhost:8000"

    @task(4)
    def get_forecast_delhi(self):
        self.client.get("/api/v1/forecasts/8118?horizon_hours=24&log=false")

    @task(1)
    def get_health(self):
        self.client.get("/health")