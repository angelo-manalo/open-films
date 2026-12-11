import { GLSceneDef } from "../../gl/engine";
import { GL_SCENES as PASSED } from "../playstation-toys/GLScenes";
import { MAKERS_SCENE } from "./makers";
import { TOWN } from "./town";

/** The whole film: the passed 43 seconds as they are, then the makers' bench and the two houses. */
export const GL_SCENES: GLSceneDef[] = [...PASSED, MAKERS_SCENE, TOWN];
