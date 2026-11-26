"""
deploiement_prefect.py
Enregistre les flows programmés et lance le worker.
"""

from prefect import serve

from pipeline_prefect import flow_all, flow_evaluate

if __name__ == "__main__":
    deploiement_all = flow_all.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",
    )
    deploiement_evaluate = flow_evaluate.to_deployment(
        name="ml-pipeline-evaluate",
        cron="0 3 * * *",
    )
    serve(deploiement_all, deploiement_evaluate)