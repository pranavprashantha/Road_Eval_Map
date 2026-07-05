import { useState, useEffect } from "react";
import "./Landing.css";
import { Link } from "react-router-dom";
import { Map, Camera, Brain, ChartColumn } from 'lucide-react';
import { ChevronRight } from "lucide-react";
import { Layers, Droplets, Waypoints, TriangleAlert } from "lucide-react";
import road_img from "../assets/road_img.png";

export default function Landing() {

  const process = [
    {icon: Camera, label: "Street Images", content: "Visual data collection"},
    {icon: Brain, label: "ML Analysis", content: "Automated assessment"},
    {icon: ChartColumn, label: "Segment Score", content: "Condition rating"},
    {icon: Map, label: "Map Visualization", content: "Spatial display"}
  ]

  const criteria = [
    {icon: Layers, label: "Surface Condition", content: "Pavement cracks, potholes, and structural integrity"},
    {icon: Droplets, label: "Drainage Quality", content: "Edge drainage and surface water management"},
    {icon: Waypoints, label: "Edge Stability", content: "Shoulder condition and lateral support"},
    {icon: TriangleAlert, label: "Traffic Impact", content: "Usage patterns and load-related wear"}
  ]

  return (
    <>
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Arimo:ital,wght@0,400..700;1,400..700&display=swap');
    </style>
    <body id="root">
      <header className="top">
        <nav className="nav-bar">
          <div className="nav-name">
            <span>Strata | Road Infrastructure Assessment</span>
          </div>

          <div className="nav-links">
            <ul>
              <li><a href="/#About" className="inline-links">About</a></li>
              <li><a href="/#Classifications" className="inline-links">Classifications</a></li>
              <li><a href="/#Criteria" className="inline-links">Criteria</a></li>
              <li><Link to="/map" className="inline-button">View Map</Link></li>
            </ul>
          </div>
        </nav>
      </header>

      <main>

        <section className="Hero">

          <div className="main-text">
            <div className="hero-text">
              <h1 className="hero-title">Mapping Road Conditions Through Data</h1>

              <p className="hero-para">A comprehensive GIS analysis of regional road infrastructure,
                providing data-driven insights into road conditions and maintenance priorities 
                across the network.</p>
      
              <Link to="/map" className="map-link">
                <span>Explore the Map</span>
                <span className="arrow">→</span>
              </Link>
            </div>

            <div className="hero-picture">
              <img src={road_img} className="hero-img"></img>
            </div>

          </div>

        </section>

        <section className="How">
          <h2 className="sub-headers" id="how-sub">How It Works</h2>
          <p className="step-explain">Our ML-powered system transforms street imagery into actionable road condition data</p>
          <div className="how-diagram">
            {process.map((step, index) => (
              <div className="step-block">
                <div key={step.label} className="step">
                  <div className="step-icon-div">
                    <step.icon className="step-icon"></step.icon>
                  </div>

                  <h3 className="step-label">{step.label}</h3>
                  <p className="step-content">{step.content}</p>
                </div>

              {index < process.length - 1 && (
                <ChevronRight className="arrow2"></ChevronRight>
              )}
              </div>
            ))}
          </div>
        </section>

        <section className="About" id="About">
          <h2 className="sub-headers">About the Project</h2>
          <p>
            This GIS project systematically evaluates road conditions across the region using 
            standardized assessment criteria. By combining field data collection with spatial 
            analysis, we create an accurate picture of infrastructure health.
          </p>
          <p>
            The resulting dataset enables transportation planners and maintenance teams to 
            prioritize resources effectively, targeting roads most in need of repair while 
            tracking overall network performance over time.
          </p>
          <p>
            Our approach emphasizes objectivity and consistency, ensuring that condition 
            assessments remain reliable across different evaluators and time periods.
          </p>
        </section>

        <section className="Classifications" id="Classifications">
          <h2 className="sub-headers">Road Condition Classifications</h2>
          <p>
            Roads are classified into five condition levels based on surface quality, 
            structural integrity, and maintenance needs.
          </p>

          <ul className="class-list">
            <li>
              <div className="class excellent">
                <span className="class-dot"></span>
                <div className="class-content">
                  <h4>Excellent</h4>
                  <p>Well-maintained, smooth surface</p>
                </div>
              </div>
            </li>

            <li>
              <div className="class good">
                <span className="class-dot"></span>
                <div className="class-content">
                  <h4>Good</h4>
                  <p>Minor wear, generally smooth</p>
                </div>
              </div>
            </li>

            <li>
              <div className="class fair">
                <span className="class-dot"></span>
                <div className="class-content">
                  <h4>Fair</h4>
                  <p>Moderate defects, some roughness</p>
                </div>
              </div>
            </li>

            <li>
              <div className="class poor">
                <span className="class-dot"></span>
                <div className="class-content">
                  <h4>Poor</h4>
                  <p>Significant deterioration</p>
                </div>
              </div>
            </li>

            <li>
              <div className="class critical">
                <span className="class-dot"></span>
                <div className="class-content">
                  <h4>Critical</h4>
                  <p>Severe damage, immediate attention needed</p>
                </div>
              </div>
            </li>


          </ul>
        </section>

        <section className="Criteria" id="Criteria">
          <h2 className="sub-headers">Assessment Criteria</h2>
          <p className="criteria-intro">
            Each road segment is evaluated using a standardized scoring system that considers
            multiple factors of road condition and performance.
          </p>
          <p className="criteria-subintro">
            Multiple visual and structural indicators are aggregated into a final road condition score.
          </p>

          <div className="criteria-grid">
            {criteria.map((item) => (
              <div className="criteria-card" key={item.label}>
                <div className="criteria-icon-div">
                  <item.icon className="criteria-icon"></item.icon>
                </div>
                <div className="criteria-content">
                  <h4>{item.label}</h4>
                  <p>{item.content}</p>
                </div>
              </div>
            ))}
          </div>
        </section>

      </main>
    </body>
    </>
  )
}