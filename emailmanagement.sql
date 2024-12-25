-- phpMyAdmin SQL Dump
-- version 4.8.5
-- https://www.phpmyadmin.net/
--
-- 主机： localhost
-- 生成日期： 2024-12-22 00:33:55
-- 服务器版本： 5.7.26
-- PHP 版本： 7.3.4

SET SQL_MODE = "NO_AUTO_VALUE_ON_ZERO";
SET AUTOCOMMIT = 0;
START TRANSACTION;
SET time_zone = "+00:00";


/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!40101 SET NAMES utf8mb4 */;

--
-- 数据库： `emailmanagement`
--

-- --------------------------------------------------------

--
-- 表的结构 `contacts`
--

CREATE TABLE `contacts` (
  `uid` int(10) UNSIGNED NOT NULL,
  `username` varchar(25) DEFAULT NULL,
  `email` varchar(50) DEFAULT NULL,
  `cellphone` bigint(11) DEFAULT NULL,
  `address` varchar(100) DEFAULT NULL,
  `password` varchar(1000) DEFAULT NULL
) ENGINE=MyISAM DEFAULT CHARSET=utf8;

--
-- 转存表中的数据 `contacts`
--

INSERT INTO `contacts` (`uid`, `username`, `email`, `cellphone`, `address`, `password`) VALUES
(1, 'root', 'root@root', 123, 'root', 'root'),
(2, '李四', 'lisi@example.com', 13900139000, '上海市浦东新区', '123'),
(3, '王五', 'wangwu@example.com', 13700137000, '广州市天河区', '123'),
(6, 'yolo', '123@123', 123, '123', 'pbkdf2:sha256:600000$dBp7kKwF2A5mAa3C$d1bd9d618825cc2830e80b2e9584579ac51eaf604aeaef4e6579cdeb28cf5ee4');

-- --------------------------------------------------------

--
-- 表的结构 `copy_recipients`
--

CREATE TABLE `copy_recipients` (
  `cid` int(10) UNSIGNED NOT NULL,
  `eid` int(10) UNSIGNED NOT NULL,
  `uid` int(10) UNSIGNED NOT NULL
) ENGINE=MyISAM DEFAULT CHARSET=utf8;

--
-- 转存表中的数据 `copy_recipients`
--

INSERT INTO `copy_recipients` (`cid`, `eid`, `uid`) VALUES
(1, 1, 3),
(2, 2, 1),
(3, 3, 2);

-- --------------------------------------------------------

--
-- 表的结构 `emails`
--

CREATE TABLE `emails` (
  `eid` int(10) UNSIGNED NOT NULL,
  `title` varchar(120) DEFAULT NULL,
  `uid` int(10) UNSIGNED NOT NULL,
  `create_time` datetime DEFAULT NULL,
  `reply_id` int(10) DEFAULT NULL,
  `textbody` text,
  `is_deleted` tinyint(1) NOT NULL
) ENGINE=MyISAM DEFAULT CHARSET=utf8;

--
-- 转存表中的数据 `emails`
--

INSERT INTO `emails` (`eid`, `title`, `uid`, `create_time`, `reply_id`, `textbody`, `is_deleted`) VALUES
(1, '会议通知', 1, '2024-12-17 12:15:00', NULL, '请���位于本周五下午三点参加会议。', 0),
(2, '项目报告', 2, '2024-06-06 15:09:19', NULL, '附件是本月项目的进度报告，请查收。', 0),
(3, '活动邀请', 3, '2024-06-06 15:09:19', NULL, '诚邀您参加下周的技术交流会。', 0),
(21, 'test', 1, '2024-12-19 19:10:07', NULL, 'test\r\n', 0),
(12, 'test2', 1, '2024-12-12 09:12:19', NULL, 'hello', 0),
(13, 'test', 2, '2024-12-12 09:16:53', NULL, 'hello', 0);

-- --------------------------------------------------------

--
-- 表的结构 `mail_recipients`
--

CREATE TABLE `mail_recipients` (
  `mid` int(10) UNSIGNED NOT NULL,
  `eid` int(10) UNSIGNED NOT NULL,
  `uid` int(10) UNSIGNED NOT NULL,
  `is_deleted` tinyint(1) NOT NULL,
  `is_read` tinyint(1) NOT NULL
) ENGINE=MyISAM DEFAULT CHARSET=utf8;

--
-- 转存表中的数据 `mail_recipients`
--

INSERT INTO `mail_recipients` (`mid`, `eid`, `uid`, `is_deleted`) VALUES
(1, 1, 2,0),
(2, 1, 3,0),
(3, 2, 1,0),
(7, 4, 2,0),
(24, 21, 2,0),
(16, 13, 1,0),
(15, 12, 2,0);

--
-- 转储表的索引
--

--
-- 表的索引 `contacts`
--
ALTER TABLE `contacts`
  ADD PRIMARY KEY (`uid`);

--
-- 表的索引 `copy_recipients`
--
ALTER TABLE `copy_recipients`
  ADD PRIMARY KEY (`cid`),
  ADD KEY `eid` (`eid`),
  ADD KEY `uid` (`uid`);

--
-- 表的索引 `emails`
--
ALTER TABLE `emails`
  ADD PRIMARY KEY (`eid`),
  ADD KEY `uid` (`uid`);

--
-- 表的索引 `mail_recipients`
--
ALTER TABLE `mail_recipients`
  ADD PRIMARY KEY (`mid`),
  ADD KEY `eid` (`eid`),
  ADD KEY `uid` (`uid`);

--
-- 在导出的表使用AUTO_INCREMENT
--

--
-- 使用表AUTO_INCREMENT `contacts`
--
ALTER TABLE `contacts`
  MODIFY `uid` int(10) UNSIGNED NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=7;

--
-- 使用表AUTO_INCREMENT `copy_recipients`
--
ALTER TABLE `copy_recipients`
  MODIFY `cid` int(10) UNSIGNED NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=4;

--
-- 使用表AUTO_INCREMENT `emails`
--
ALTER TABLE `emails`
  MODIFY `eid` int(10) UNSIGNED NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=22;

--
-- 使用表AUTO_INCREMENT `mail_recipients`
--
ALTER TABLE `mail_recipients`
  MODIFY `mid` int(10) UNSIGNED NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=25;

-- 修改 mail_recipients 表结构
ALTER TABLE mail_recipients 
  MODIFY mid int(10) UNSIGNED NOT NULL AUTO_INCREMENT,
  MODIFY is_deleted tinyint(1) NOT NULL DEFAULT 0;

-- 修改 emails 表结构
ALTER TABLE emails 
  MODIFY eid int(10) UNSIGNED NOT NULL AUTO_INCREMENT,
  MODIFY create_time datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  MODIFY is_deleted tinyint(1) NOT NULL DEFAULT 0;
COMMIT;

/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
