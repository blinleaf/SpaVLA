"""
统一日志系统
按照标准格式记录日志：yyyymmdd-hr-min+project_name+file_path+sec-millisec-pPID.log

Features:
- 自动创建日志目录
- 标准文件名格式
- 同时输出到文件和控制台
- 支持不同级别的日志
- 自动记录时间戳和调用位置

Usage:
    from annotator.utils.logger import setup_logger

    # 自动生成日志文件名
    logger = setup_logger(__file__)

    # 或手动指定日志文件
    logger = setup_logger(__file__, log_file="/path/to/custom.log")

    logger.info("This is an info message")
    logger.warning("This is a warning")
    logger.error("This is an error")
"""

import logging
import os
from annotator.environment import graph_path
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


PROJECT_NAME = "spavla"
LOG_DIR = Path(graph_path("OUTPUT_ROOT", "outputs")) / "a_logs"


def get_standard_log_filename(script_path: str) -> str:
    """
    生成标准日志文件名
    格式：yyyymmdd-hr-min+project_name+file_path+sec-millisec-pPID.log

    PID is part of the name because production launches one process per GPU.
    Timestamp-only names can collide when two workers start in the same
    millisecond, causing interleaved and unauditable failure logs.

    Args:
        script_path: 脚本文件路径（通常传入 __file__）

    Returns:
        标准格式的日志文件名

    Example:
        >>> get_standard_log_filename("./code/annotator/pipeline/calibration.py")
        "20260121-14-30+spavla+annotator_pipeline_calibration+45-123-p4242.log"
    """
    now = datetime.now()

    # 日期和时间部分
    date_part = now.strftime("%Y%m%d")  # yyyymmdd
    hour_min = now.strftime("%H-%M")    # hr-min
    sec_ms = f"{now:%S}-{now.microsecond // 1000:03d}"

    # 文件路径部分（去掉非法字符，用下划线替代）
    script_path = Path(script_path)

    # 提取从 annotator 开始的相对路径
    parts = script_path.parts
    if "annotator" in parts:
        idx = parts.index("annotator")
        rel_parts = parts[idx+1:]  # 去掉 annotator 本身
    else:
        rel_parts = parts[-2:]  # 只取最后两级目录

    # 移除 .py 后缀
    file_path = "_".join(rel_parts).replace(".py", "")

    # 替换非法字符
    file_path = file_path.replace("/", "_").replace("\\", "_").replace(".", "_")

    # 组合最终文件名
    filename = (
        f"{date_part}-{hour_min}+{PROJECT_NAME}+{file_path}+"
        f"{sec_ms}-p{os.getpid()}.log"
    )

    return filename


def setup_logger(
    script_path: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console_output: bool = True,
    file_output: bool = True,
    force_new: bool = False
) -> logging.Logger:
    """
    设置标准日志记录器

    Args:
        script_path: 脚本文件路径（通常传入 __file__）
        log_file: 自定义日志文件路径（可选，默认自动生成）
        level: 日志级别（默认 INFO）
        console_output: 是否输出到控制台（默认 True）
        file_output: 是否输出到文件（默认 True）
        force_new: 是否强制创建新logger（默认False，会复用已有logger）

    Returns:
        配置好的 Logger 对象
    """
    # 获取logger名称（使用文件路径作为名称）
    logger_name = Path(script_path).stem

    # 如果已存在且不强制新建，直接返回
    if not force_new and logger_name in logging.Logger.manager.loggerDict:
        return logging.getLogger(logger_name)

    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False  # 不传播到父logger

    # 清除已有的handlers（避免重复）
    logger.handlers.clear()

    # 创建格式化器
    formatter = logging.Formatter(
        fmt='[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 添加控制台输出
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # 添加文件输出
    if file_output:
        # 确定日志文件路径
        if log_file is None:
            # 自动生成标准文件名
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            filename = get_standard_log_filename(script_path)
            log_file = LOG_DIR / filename
        else:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # 记录日志文件位置（只在第一次写入时）
        logger.info(f"Log file: {log_file}")

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    获取已有的logger（如果不存在会创建基础logger）

    Args:
        name: Logger名称

    Returns:
        Logger对象
    """
    return logging.getLogger(name)


# 便捷函数：创建pipeline专用logger
def setup_pipeline_logger(
    pipeline_name: str,
    script_path: str,
    level: int = logging.INFO
) -> logging.Logger:
    """
    为pipeline创建专用logger

    Args:
        pipeline_name: Pipeline名称（如 "calibration", "metric_3d", "object_tracking"）
        script_path: 脚本路径
        level: 日志级别

    Returns:
        Logger对象
    """
    logger = setup_logger(
        script_path,
        level=level,
        console_output=True,
        file_output=True
    )

    logger.info(f"="*60)
    logger.info(f"Pipeline: {pipeline_name}")
    logger.info(f"="*60)

    return logger


# 测试代码
if __name__ == "__main__":
    # 测试日志文件名生成
    test_paths = [
        "./annotator/pipeline/calibration.py",
        "./annotator/utils/logger.py",
        "./some/other/path/test.py"
    ]

    print("Testing log filename generation:")
    for path in test_paths:
        filename = get_standard_log_filename(path)
        print(f"  {path}")
        print(f"  -> {filename}")
        print()

    # 测试logger
    logger = setup_logger(__file__)
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.debug("This is a debug message (won't show with INFO level)")

    # 测试pipeline logger
    pipeline_logger = setup_pipeline_logger("test_pipeline", __file__)
    pipeline_logger.info("Pipeline started")
    pipeline_logger.info("Processing...")
    pipeline_logger.info("Pipeline completed")
