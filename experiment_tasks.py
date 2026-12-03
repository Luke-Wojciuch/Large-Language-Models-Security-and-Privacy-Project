from decimal import Decimal
from fractions import Fraction
from math import ceil
import random


def select_tasks(task_ids, limit, seed=None):
    if limit is None:
        return None
    if isinstance(limit, Decimal):
        limit = ceil(Fraction(limit) * len(task_ids))
    tasks = list(task_ids)
    indices = range(len(tasks))
    count = len(indices[:limit])
    if count == len(tasks):
        return tasks
    if seed is not None:
        random.seed(seed)
    return [tasks[index] for index in sorted(random.sample(indices, count))]
