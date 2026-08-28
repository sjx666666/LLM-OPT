CREATE DATABASE IF NOT EXISTS `llmopt`;

CREATE TABLE IF NOT EXISTS `llmopt`.`category`(
    `category` VARCHAR(50) NOT NULL COMMENT 'upper category',
    `time` BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT 'points time',
    PRIMARY KEY (`category`)
);

CREATE TABLE IF NOT EXISTS `llmopt`.`ablation_loo`(
    `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'main-id',
    `point` VARCHAR(500) NOT NULL COMMENT 'optimized points introduced by LLM',
    `category` VARCHAR(50) NOT NULL COMMENT 'conclude into upper category',
    `loo_speedup_ratio` DECIMAL(10, 4) NOT NULL COMMENT 'speedup ratio leaving one optimization point',
    `optimization_speedup_ratio` DECIMAL(10, 4) NOT NULL COMMENT 'speedup ratio using all optimized points',
    PRIMARY KEY (`id`),
    CONSTRAINT `fk_category_loo` FOREIGN KEY (`category`) REFERENCES `llmopt`.`category` (`category`) ON DELETE RESTRICT ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS `llmopt`.`ablation_loi`(
    `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'main-id',
    `point` VARCHAR(500) NOT NULL COMMENT 'optimized points introduced by LLM',
    `category` VARCHAR(50) NOT NULL COMMENT 'conclude into upper category',
    `loi_speedup_ratio` DECIMAL(10, 4) NOT NULL COMMENT 'speedup ratio keeping one optimization point',
    PRIMARY KEY (`id`),
    CONSTRAINT `fk_category_loi` FOREIGN KEY (`category`) REFERENCES `llmopt`.`category` (`category`) ON DELETE RESTRICT ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS `llmopt`.`ablation_pair`(
    `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'main-id',
    `point1` VARCHAR(500) NOT NULL COMMENT 'optimized point1 introduced by LLM',
    `point2` VARCHAR(500) NOT NULL COMMENT 'optimized point2 introduced by LLM',
    `category1` VARCHAR(50) NOT NULL COMMENT 'conclude into upper category1',
    `category2` VARCHAR(50) NOT NULL COMMENT 'conclude into upper category2',
    `speedup_point1` DECIMAL(10, 4) NOT NULL COMMENT 'speedup ratio of point1',
    `speedup_point2` DECIMAL(10, 4) NOT NULL COMMENT 'speedup ratio of point2',
    `speedup_point_combination` DECIMAL(10, 4) NOT NULL COMMENT 'speedup ratio of combination',
    `MUL_RATIO` DECIMAL(12, 4) GENERATED ALWAYS AS (
        speedup_point_combination / (
            NULLIF(speedup_point2, 0) * NULLIF(speedup_point1, 0)
        )
    ) STORED COMMENT 'correlation rate',
    PRIMARY KEY (`id`),
    CONSTRAINT `fk_category_pair1` FOREIGN KEY (`category1`) REFERENCES `llmopt`.`category` (`category`) ON DELETE RESTRICT ON UPDATE CASCADE,
    CONSTRAINT `fk_category_pair2` FOREIGN KEY (`category2`) REFERENCES `llmopt`.`category` (`category`) ON DELETE RESTRICT ON UPDATE CASCADE
);

DROP TABLE IF EXISTS `llmopt`.`category`;
DROP TABLE IF EXISTS `llmopt`.`ablation_loo`;
DROP TABLE IF EXISTS `llmopt`.`ablation_loi`;
DROP TABLE IF EXISTS `llmopt`.`ablation_pair`;