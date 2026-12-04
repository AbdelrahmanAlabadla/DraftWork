from app.jobs import celery_app
from app.jobs.tasks import generate_exam


def test_worker_has_no_embedding_warmup_task():
    assert "genexam.warmup_embeddings" not in celery_app.celery_app.tasks


def test_exam_task_timeout_leaves_a_soft_limit_window():
    assert generate_exam.soft_time_limit >= 90
    assert generate_exam.time_limit > generate_exam.soft_time_limit
